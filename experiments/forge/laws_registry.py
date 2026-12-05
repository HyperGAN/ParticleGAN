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
VALID_THEORY_DOMAIN_KINDS = frozenset({"law", "action_functional"})
VALID_THEORY_DOMAIN_SCOPES = frozenset({"general_dl", "generative", "adversarial", "variational_work"})
VALID_MECHANISM_STATUSES = ("addressed", "partial", "unaddressed", "not_applicable")
_LAW_ID = re.compile(r"[a-z][a-z0-9_-]*")
_CAPABILITY_ID = re.compile(r"[a-z][a-z0-9_]*")
_ANCHOR = re.compile(r"[a-z0-9][a-z0-9_-]*")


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


def _validate_capability_refs(raw, label: str, *, allow_empty: bool = False) -> list[str]:
    if not isinstance(raw, list):
        raise ValueError(f"laws registry: {label} must be a list")
    if not allow_empty and not raw:
        raise ValueError(f"laws registry: {label} must be a nonempty list")
    seen: set[str] = set()
    out: list[str] = []
    for cid in raw:
        text = _nonempty_text(cid, f"{label} entry")
        if not _CAPABILITY_ID.fullmatch(text):
            raise ValueError(f"laws registry: invalid capability id {text!r} in {label}")
        if text in seen:
            raise ValueError(f"laws registry: duplicate capability id {text!r} in {label}")
        seen.add(text)
        out.append(text)
    return out


def _validate_principles(raw, seen_law_ids: set[str]) -> list[dict]:
    if not isinstance(raw, list):
        raise ValueError("laws registry: principles must be a list")
    required = {"id", "title", "question", "doc_anchor", "capabilities"}
    optional = {"doc_path"}
    seen_principles: set[str] = set()
    out: list[dict] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError("laws registry: each principle entry must be a JSON object")
        keys = set(entry)
        missing = required - keys
        extra = keys - (required | optional)
        if missing or extra:
            raise ValueError(
                f"laws registry: principle entry fields mismatch "
                f"(missing={sorted(missing)}, unexpected={sorted(extra)})"
            )
        pid = _nonempty_text(entry["id"], "principle id")
        if not _LAW_ID.fullmatch(pid):
            raise ValueError(f"laws registry: invalid principle id {pid!r}")
        if pid in seen_principles:
            raise ValueError(f"laws registry: duplicate principle id {pid!r}")
        if pid in seen_law_ids:
            raise ValueError(f"laws registry: principle id {pid!r} collides with active law id")
        seen_principles.add(pid)
        _nonempty_text(entry["title"], f"principle {pid} title")
        _nonempty_text(entry["question"], f"principle {pid} question")
        anchor = _nonempty_text(entry["doc_anchor"], f"principle {pid} doc_anchor")
        if not _ANCHOR.fullmatch(anchor):
            raise ValueError(f"laws registry: invalid doc_anchor {anchor!r} for principle {pid}")
        if "doc_path" in entry:
            _safe_relative_path(entry["doc_path"], f"principle {pid} doc_path")
        _validate_capability_refs(
            entry["capabilities"], f"principle {pid} capabilities", allow_empty=False
        )
        out.append(deepcopy(entry))
    return out


def _validate_theory_domains(raw, seen_law_ids: set[str], seen_principle_ids: set[str]) -> list[dict]:
    if not isinstance(raw, list):
        raise ValueError("laws registry: theory_domains must be a list")
    required = {
        "id",
        "kind",
        "title",
        "domain_scope",
        "question",
        "doc_anchor",
        "operational_laws",
        "capabilities",
    }
    optional = {"doc_path"}
    seen_domains: set[str] = set()
    out: list[dict] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError("laws registry: each theory_domain entry must be a JSON object")
        keys = set(entry)
        missing = required - keys
        extra = keys - (required | optional)
        if missing or extra:
            raise ValueError(
                f"laws registry: theory_domain entry fields mismatch "
                f"(missing={sorted(missing)}, unexpected={sorted(extra)})"
            )
        did = _nonempty_text(entry["id"], "theory_domain id")
        if not _LAW_ID.fullmatch(did):
            raise ValueError(f"laws registry: invalid theory_domain id {did!r}")
        if did in seen_domains:
            raise ValueError(f"laws registry: duplicate theory_domain id {did!r}")
        if did in seen_law_ids or did in seen_principle_ids:
            raise ValueError(
                f"laws registry: theory_domain id {did!r} collides with active law or principle id"
            )
        seen_domains.add(did)
        kind = _nonempty_text(entry["kind"], f"theory_domain {did} kind")
        if kind not in VALID_THEORY_DOMAIN_KINDS:
            raise ValueError(
                f"laws registry: theory_domain {did} kind {kind!r} must be one of "
                f"{sorted(VALID_THEORY_DOMAIN_KINDS)}"
            )
        scope = _nonempty_text(entry["domain_scope"], f"theory_domain {did} domain_scope")
        if scope not in VALID_THEORY_DOMAIN_SCOPES:
            raise ValueError(
                f"laws registry: theory_domain {did} domain_scope {scope!r} must be one of "
                f"{sorted(VALID_THEORY_DOMAIN_SCOPES)}"
            )
        _nonempty_text(entry["title"], f"theory_domain {did} title")
        _nonempty_text(entry["question"], f"theory_domain {did} question")
        anchor = _nonempty_text(entry["doc_anchor"], f"theory_domain {did} doc_anchor")
        if not _ANCHOR.fullmatch(anchor):
            raise ValueError(f"laws registry: invalid doc_anchor {anchor!r} for theory_domain {did}")
        if "doc_path" in entry:
            _safe_relative_path(entry["doc_path"], f"theory_domain {did} doc_path")
        op_laws = entry["operational_laws"]
        if not isinstance(op_laws, list) or not op_laws:
            raise ValueError(f"laws registry: theory_domain {did} operational_laws must be a nonempty list")
        seen_ops: set[str] = set()
        for oid in op_laws:
            otext = _nonempty_text(oid, f"theory_domain {did} operational_laws entry")
            if otext not in seen_law_ids:
                raise ValueError(
                    f"laws registry: theory_domain {did} operational_laws references unknown id {otext!r}"
                )
            if otext in seen_ops:
                raise ValueError(
                    f"laws registry: duplicate operational_laws id {otext!r} in theory_domain {did}"
                )
            seen_ops.add(otext)
        _validate_capability_refs(
            entry["capabilities"], f"theory_domain {did} capabilities", allow_empty=False
        )
        out.append(deepcopy(entry))
    return out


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
    optional = {"capabilities"} if schema_version == 2 else set()
    if not isinstance(entry, dict):
        raise ValueError(
            f"laws registry: sub-law under {parent_id} must be a JSON object"
        )
    keys = set(entry)
    missing = required - keys
    extra = keys - (required | optional)
    if missing or extra:
        raise ValueError(
            f"laws registry: sub-law under {parent_id} fields mismatch "
            f"(required={sorted(required)}, missing={sorted(missing)}, unexpected={sorted(extra)})"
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
        if "capabilities" in entry:
            _validate_capability_refs(
                entry["capabilities"],
                f"sub-law {sub_id} capabilities",
                allow_empty=False,
            )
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
    optional_top: set[str] = set()
    if schema_version == 2:
        required_top |= {"variational_principle", "energy_policy", "legacy_aliases"}
        optional_top |= {"principles", "theory_domains"}
    keys_top = set(document)
    missing_top = required_top - keys_top
    extra_top = keys_top - (required_top | optional_top)
    if missing_top or extra_top:
        raise ValueError(
            f"laws registry top-level fields mismatch "
            f"(missing={sorted(missing_top)}, unexpected={sorted(extra_top)})"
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
    optional_law: set[str] = set()
    if schema_version == 2:
        required_law |= {"action_factor"}
        optional_law |= {"capabilities"}
    seen_ids: set[str] = set()
    action_factors: set[str] = set()
    superseded_pairs: list[tuple[str, str]] = []
    for law in laws:
        if not isinstance(law, dict):
            raise ValueError("laws registry: each law entry must be a JSON object")
        law_keys = set(law)
        missing_law = required_law - law_keys
        extra_law = law_keys - (required_law | optional_law)
        if missing_law or extra_law:
            raise ValueError(
                f"laws registry: each law entry fields mismatch "
                f"(missing={sorted(missing_law)}, unexpected={sorted(extra_law)})"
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
            if "capabilities" in law:
                _validate_capability_refs(
                    law["capabilities"], f"law {law_id} capabilities", allow_empty=False
                )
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
        seen_principle_ids: set[str] = set()
        if "principles" in document:
            validated_principles = _validate_principles(document["principles"], seen_ids)
            seen_principle_ids = {p["id"] for p in validated_principles}
        if "theory_domains" in document:
            _validate_theory_domains(document["theory_domains"], seen_ids, seen_principle_ids)

    return deepcopy(document)


def _validate_capability_bindings_against_catalog(root: Path, registry: dict) -> None:
    """Verify capability IDs referenced in ``laws.json`` exist in ``capabilities.json`` when present."""
    from .capabilities import CAPABILITIES_REGISTRY, load_capabilities

    if not (root / CAPABILITIES_REGISTRY).is_file():
        return
    cap_reg = load_capabilities(root)
    if cap_reg is None:
        return
    valid_caps = {cap["id"] for cap in cap_reg["capabilities"]}
    for law in registry.get("laws") or ():
        for cid in law.get("capabilities") or ():
            if cid not in valid_caps:
                raise ValueError(
                    f"laws registry: law {law['id']} references unknown capability id {cid!r}"
                )
        for sub in law.get("sub_laws") or ():
            for cid in sub.get("capabilities") or ():
                if cid not in valid_caps:
                    raise ValueError(
                        f"laws registry: sub-law {sub['id']} references unknown capability id {cid!r}"
                    )
    for principle in registry.get("principles") or ():
        for cid in principle.get("capabilities") or ():
            if cid not in valid_caps:
                raise ValueError(
                    f"laws registry: principle {principle['id']} references unknown capability id {cid!r}"
                )
    for domain in registry.get("theory_domains") or ():
        for cid in domain.get("capabilities") or ():
            if cid not in valid_caps:
                raise ValueError(
                    f"laws registry: theory_domain {domain['id']} references unknown capability id {cid!r}"
                )


def load_laws(root: Path | str, load=None) -> dict | None:
    """Load and validate ``configs/forge/laws.json`` if present, else return None."""
    root = Path(root)
    path = root / LAWS_REGISTRY
    if not path.is_file():
        return None
    raw = load(LAWS_REGISTRY) if load is not None else read_json(path)
    validated = _validate_registry_document(raw)
    if load is None:
        _validate_capability_bindings_against_catalog(root, validated)
    return validated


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


def principles(root: Path | str, load=None) -> list[dict]:
    """Return ordered cross-cutting principles from schema-v2 ``laws.json`` if declared."""
    registry = load_laws(root, load=load)
    if registry is None:
        return []
    raw = registry.get("principles")
    return deepcopy(list(raw)) if isinstance(raw, list) else []


def theory_domains(root: Path | str, load=None) -> list[dict]:
    """Return ordered canonical refactored theory domains from ``laws.json`` if declared."""
    registry = load_laws(root, load=load)
    if registry is None:
        return []
    raw = registry.get("theory_domains")
    return deepcopy(list(raw)) if isinstance(raw, list) else []


def validate_laws_registry(root: Path | str) -> dict:
    """Validate the evolving laws registry and verify its backing document paths and anchors."""
    root = Path(root)
    if not (root / LAWS_REGISTRY).is_file():
        return {"status": "unavailable", "laws": 0, "sub_laws": 0}
    registry = load_laws(root)
    assert registry is not None
    root_resolved = root.resolve()
    doc_path = Path(registry["doc_path"])
    resolved = (root / doc_path).resolve()
    if not resolved.is_relative_to(root_resolved) or not resolved.is_file():
        raise ValueError(f"laws registry: doc_path must be an existing repository file: {registry['doc_path']}")

    slug_cache: dict[Path, set[str]] = {}
    for section_label, entries in (
        ("law", registry["laws"]),
        ("sub-law", (sub for law in registry["laws"] for sub in law["sub_laws"])),
        ("principle", registry.get("principles") or ()),
        ("theory_domain", registry.get("theory_domains") or ()),
    ):
        for entry in entries:
            e_doc_rel = entry.get("doc_path") or registry["doc_path"]
            e_resolved = (root / e_doc_rel).resolve()
            if not e_resolved.is_relative_to(root_resolved) or not e_resolved.is_file():
                raise ValueError(
                    f"laws registry: {section_label} {entry['id']} doc_path must be an existing "
                    f"repository file: {e_doc_rel}"
                )
            if e_resolved not in slug_cache:
                slug_cache[e_resolved] = _github_heading_slugs(
                    e_resolved.read_text(encoding="utf-8")
                )
            if entry["doc_anchor"] not in slug_cache[e_resolved]:
                raise ValueError(
                    f"laws registry: {section_label} {entry['id']} doc_anchor "
                    f"#{entry['doc_anchor']} not found in {e_doc_rel}"
                )

    sub_count = sum(len(law["sub_laws"]) for law in registry["laws"])
    return {
        "status": "valid",
        "schema_version": registry["schema_version"],
        "epistemic_status": registry["epistemic_status"],
        "laws": len(registry["laws"]),
        "sub_laws": sub_count,
    }
