"""Problem-side Capability registry and RBAC Law <-> Capability <-> Experiment deduction.

A **Capability** is an observable, implementation-independent learning capability
demanded by a task/problem (what a learner must be able to do), never a concrete
recipe or solution mechanism. Tasks declare which capabilities they ``isolates``
(discriminating without bypass shortcuts) and ``exercises`` (contextual), while
``configs/forge/laws.json`` binds evolving mathematical laws, sub-laws, and
cross-cutting principles to the capabilities they govern.

This module uses the Python standard library plus ``experiments.forge.contracts``
and ``experiments.forge.laws_registry`` (zero heavy ML dependencies).
"""
from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path
import re

from . import laws_registry
from .contracts import read_json

CAPABILITIES_REGISTRY = Path("configs/forge/capabilities.json")
TASK_DOCUMENTATION_DIR = Path("configs/forge/task-documentation")
SUPPORTED_SCHEMA_VERSIONS = frozenset({1})
VALID_DOMAIN_SCOPES = frozenset(
    {"general_dl", "generative", "adversarial", "variational_work"}
)

_CAP_ID = re.compile(r"[a-z][a-z0-9_]*")
_ANCHOR_SLUG = re.compile(r"[a-z0-9][a-z0-9_-]*")

# Solution-mechanism bleed guard: reject concrete recipe, family, optimizer,
# or solver identifiers in capability IDs and titles.
FORBIDDEN_MECHANISM_TOKENS = frozenset(
    {
        "adam",
        "adamw",
        "axiom",
        "bcap",
        "bispf",
        "dualnorm",
        "dv12",
        "e22",
        "empf",
        "extragradient",
        "fwad",
        "k3p",
        "ka2",
        "laguerre",
        "mgda",
        "muon",
        "ogda",
        "pcgrad",
        "r1r2",
        "rdtn",
        "rhbi",
        "rmsprop",
        "sbnp",
        "shampoo",
        "sinkhorn",
        "srpgan",
        "ucd",
        "unified",
    }
)
FORBIDDEN_MECHANISM_PHRASES = (
    "autograd_grad",
    "born_infeld",
    "burg_log_det",
    "ebi_tcr",
    "laguerre_mog",
    "me_adam",
    "newton_schulz",
    "polar_express",
    "prototype_atlas",
    "r1_penalty",
    "r2_penalty",
    "wfr_core",
)


def _nonempty_text(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"capabilities registry: {label} must be nonempty text")
    return value


def _safe_relative_path(value, label: str) -> str:
    text = _nonempty_text(value, label)
    path = Path(text)
    if path.is_absolute() or "\\" in text or ".." in path.parts:
        raise ValueError(f"capabilities registry: {label} must be a repository-relative path")
    return text


def _normalize_for_bleed_check(text: str) -> tuple[str, set[str]]:
    normalized = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    tokens = {tok for tok in normalized.split("_") if tok}
    return normalized, tokens


def check_solution_mechanism_bleed(text: str, label: str) -> None:
    """Reject recipe, family, or concrete mechanism names in capability IDs/titles."""
    normalized, tokens = _normalize_for_bleed_check(text)
    hit_tokens = sorted(tokens & FORBIDDEN_MECHANISM_TOKENS)
    if hit_tokens:
        raise ValueError(
            f"capabilities registry: {label} {text!r} leaks solution-side mechanism "
            f"term(s) {hit_tokens}"
        )
    padded = f"_{normalized}_"
    hit_phrases = [
        phrase for phrase in FORBIDDEN_MECHANISM_PHRASES if f"_{phrase}_" in padded
    ]
    if hit_phrases:
        raise ValueError(
            f"capabilities registry: {label} {text!r} leaks solution-side mechanism "
            f"term(s) {hit_phrases}"
        )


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


def _validate_string_list(
    raw,
    label: str,
    *,
    allow_empty: bool = False,
) -> list[str]:
    if not isinstance(raw, list):
        raise ValueError(f"capabilities registry: {label} must be a list")
    if not allow_empty and not raw:
        raise ValueError(f"capabilities registry: {label} must be a nonempty list")
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        text = _nonempty_text(item, f"{label} entry")
        if text in seen:
            raise ValueError(f"capabilities registry: duplicate entry {text!r} in {label}")
        seen.add(text)
        out.append(text)
    return out


def _validate_theory_anchor(ref: str, label: str) -> tuple[str, str]:
    text = _nonempty_text(ref, label)
    file_part, sep, anchor = text.partition("#")
    if not sep or not file_part or not anchor:
        raise ValueError(
            f"capabilities registry: {label} {text!r} must have '<relative-doc>#<slug>' format"
        )
    _safe_relative_path(file_part, f"{label} path")
    if not _ANCHOR_SLUG.fullmatch(anchor):
        raise ValueError(f"capabilities registry: invalid anchor slug {anchor!r} in {label}")
    return file_part, anchor


def _validate_capability_entry(entry, seen_ids: set[str]) -> dict:
    required = {
        "id",
        "title",
        "description",
        "domain_scope",
        "primary_observables",
        "bypass_risks",
        "theory_anchors",
    }
    if not isinstance(entry, dict) or set(entry) != required:
        raise ValueError(
            f"capabilities registry: each capability must have exact fields {sorted(required)}"
        )
    cap_id = _nonempty_text(entry["id"], "capability id")
    if not _CAP_ID.fullmatch(cap_id):
        raise ValueError(
            f"capabilities registry: invalid capability id {cap_id!r} (expected snake_case)"
        )
    if cap_id in seen_ids:
        raise ValueError(f"capabilities registry: duplicate capability id {cap_id!r}")
    seen_ids.add(cap_id)
    check_solution_mechanism_bleed(cap_id, f"capability id {cap_id!r}")

    title = _nonempty_text(entry["title"], f"capability {cap_id} title")
    check_solution_mechanism_bleed(title, f"capability {cap_id} title")
    _nonempty_text(entry["description"], f"capability {cap_id} description")

    scope = _nonempty_text(entry["domain_scope"], f"capability {cap_id} domain_scope")
    if scope not in VALID_DOMAIN_SCOPES:
        raise ValueError(
            f"capabilities registry: capability {cap_id} domain_scope {scope!r} "
            f"must be one of {sorted(VALID_DOMAIN_SCOPES)}"
        )

    _validate_string_list(
        entry["primary_observables"],
        f"capability {cap_id} primary_observables",
        allow_empty=False,
    )
    _validate_string_list(
        entry["bypass_risks"],
        f"capability {cap_id} bypass_risks",
        allow_empty=True,
    )
    anchors = _validate_string_list(
        entry["theory_anchors"],
        f"capability {cap_id} theory_anchors",
        allow_empty=True,
    )
    for ref in anchors:
        _validate_theory_anchor(ref, f"capability {cap_id} theory_anchors")
    return deepcopy(entry)


def _validate_registry_document(document: dict) -> dict:
    if not isinstance(document, dict):
        raise ValueError("capabilities registry must be a JSON object")
    schema_version = document.get("schema_version")
    if type(schema_version) is not int or schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"capabilities registry: schema_version must be one of {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
        )
    required_top = {
        "schema_version",
        "epistemic_status",
        "doc_path",
        "description",
        "capabilities",
    }
    if set(document) != required_top:
        raise ValueError(
            f"capabilities registry must contain exact top-level fields {sorted(required_top)}"
        )
    _nonempty_text(document["epistemic_status"], "epistemic_status")
    _safe_relative_path(document["doc_path"], "doc_path")
    _nonempty_text(document["description"], "description")

    caps = document["capabilities"]
    if not isinstance(caps, list) or not caps:
        raise ValueError("capabilities registry: capabilities must be a nonempty list")

    seen_ids: set[str] = set()
    for entry in caps:
        _validate_capability_entry(entry, seen_ids)
    return deepcopy(document)


def load_capabilities(root: Path | str, load=None) -> dict | None:
    """Load and validate ``configs/forge/capabilities.json`` if present, else return None."""
    root = Path(root)
    path = root / CAPABILITIES_REGISTRY
    if not path.is_file():
        return None
    raw = load(CAPABILITIES_REGISTRY) if load is not None else read_json(path)
    return _validate_registry_document(raw)


def capability_ids(root: Path | str, load=None) -> list[str]:
    """Return ordered canonical capability IDs from ``configs/forge/capabilities.json``."""
    registry = load_capabilities(root, load=load)
    if registry is None:
        return []
    return [cap["id"] for cap in registry["capabilities"]]


def capabilities_by_id(root: Path | str, load=None) -> dict[str, dict]:
    """Return an ordered mapping of capability ID -> capability definition."""
    registry = load_capabilities(root, load=load)
    if registry is None:
        return {}
    return {cap["id"]: cap for cap in registry["capabilities"]}


def validate_capabilities_registry(root: Path | str) -> dict:
    """Validate ``configs/forge/capabilities.json`` and verify all doc paths and anchors."""
    root = Path(root)
    if not (root / CAPABILITIES_REGISTRY).is_file():
        return {"status": "unavailable", "capabilities": 0}
    registry = load_capabilities(root)
    assert registry is not None

    root_resolved = root.resolve()
    doc_resolved = (root / registry["doc_path"]).resolve()
    if not doc_resolved.is_relative_to(root_resolved) or not doc_resolved.is_file():
        raise ValueError(
            f"capabilities registry: doc_path must be an existing repository file: "
            f"{registry['doc_path']}"
        )

    # A new empirical demand can precede its theoretical explanation.
    awaiting_theory = [cap["id"] for cap in registry["capabilities"] if not cap["theory_anchors"]]
    if awaiting_theory:
        bindings = capability_to_laws(root, cap_reg=registry)
        for cid in awaiting_theory:
            if any(bindings[cid].values()):
                raise ValueError(f"capabilities registry: {cid} has theory bindings and requires a theory_anchor")

    slug_cache: dict[Path, set[str]] = {}
    for cap in registry["capabilities"]:
        for ref in cap["theory_anchors"]:
            file_part, anchor = _validate_theory_anchor(
                ref, f"capability {cap['id']} theory_anchors"
            )
            dest = (root / file_part).resolve()
            if not dest.is_relative_to(root_resolved) or not dest.is_file():
                raise ValueError(
                    f"capabilities registry: capability {cap['id']} theory_anchor "
                    f"targets missing file {file_part!r}"
                )
            if dest not in slug_cache:
                slug_cache[dest] = _github_heading_slugs(dest.read_text(encoding="utf-8"))
            if anchor not in slug_cache[dest]:
                raise ValueError(
                    f"capabilities registry: capability {cap['id']} theory_anchor "
                    f"#{anchor} not found in {file_part}"
                )

    return {
        "status": "valid",
        "schema_version": registry["schema_version"],
        "epistemic_status": registry["epistemic_status"],
        "capabilities": len(registry["capabilities"]),
    }


def validate_task_capabilities(
    doc: dict,
    valid_capability_ids: Iterable[str],
    *,
    required: bool = False,
) -> dict[str, list[str]] | None:
    """Validate optional or required ``capabilities`` block on a task sidecar document."""
    if not isinstance(doc, dict):
        raise ValueError("task documentation must be a JSON object")
    task_label = str(doc.get("task_id") or "<task>")
    block = doc.get("capabilities")
    if block is None:
        if required:
            raise ValueError(f"task {task_label}: missing required 'capabilities' block")
        return None
    if not isinstance(block, dict) or set(block) != {"isolates", "exercises"}:
        raise ValueError(
            f"task {task_label}: capabilities must be an object with exact keys "
            f"['exercises', 'isolates']"
        )

    valid_set = set(valid_capability_ids)
    normalized: dict[str, list[str]] = {}
    for role in ("isolates", "exercises"):
        raw_list = block[role]
        if not isinstance(raw_list, list):
            raise ValueError(f"task {task_label}: capabilities.{role} must be a list")
        seen_role: set[str] = set()
        clean_list: list[str] = []
        for cid in raw_list:
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError(
                    f"task {task_label}: capabilities.{role} entries must be nonempty strings"
                )
            if cid not in valid_set:
                raise ValueError(
                    f"task {task_label}: unknown capability id {cid!r} in capabilities.{role}"
                )
            if cid in seen_role:
                raise ValueError(
                    f"task {task_label}: duplicate capability id {cid!r} in capabilities.{role}"
                )
            seen_role.add(cid)
            clean_list.append(cid)
        normalized[role] = clean_list

    overlap = sorted(set(normalized["isolates"]) & set(normalized["exercises"]))
    if overlap:
        raise ValueError(
            f"task {task_label}: capabilities.isolates and capabilities.exercises must be "
            f"disjoint; overlap={overlap}"
        )
    if not normalized["isolates"] and not normalized["exercises"]:
        raise ValueError(
            f"task {task_label}: capabilities must declare at least one capability in "
            f"isolates or exercises"
        )
    return normalized


def _resolve_laws_reg(root: Path | str, load=None, *, laws_reg: dict | None = None) -> dict | None:
    if laws_reg is not None:
        return laws_reg
    return laws_registry.load_laws(root, load=load)


def _resolve_cap_reg(root: Path | str, load=None, *, cap_reg: dict | None = None) -> dict | None:
    if cap_reg is not None:
        return cap_reg
    return load_capabilities(root, load=load)


def principles_list(
    root: Path | str,
    load=None,
    *,
    laws_reg: dict | None = None,
) -> list[dict]:
    """Return ordered cross-cutting principles declared in ``configs/forge/laws.json``."""
    reg = _resolve_laws_reg(root, load=load, laws_reg=laws_reg)
    if not reg:
        return []
    raw = reg.get("principles")
    return deepcopy(list(raw)) if isinstance(raw, list) else []


def principle_to_capabilities(
    root: Path | str,
    load=None,
    *,
    laws_reg: dict | None = None,
) -> dict[str, list[str]]:
    """Map each cross-cutting principle ID in ``laws.json`` to its capability IDs."""
    out: dict[str, list[str]] = {}
    for principle in principles_list(root, load=load, laws_reg=laws_reg):
        caps = list(principle.get("capabilities") or [])
        out[principle["id"]] = caps
    return out


def theory_domains_list(
    root: Path | str,
    load=None,
    *,
    laws_reg: dict | None = None,
) -> list[dict]:
    """Return ordered canonical refactored theory domains declared in ``configs/forge/laws.json``."""
    reg = _resolve_laws_reg(root, load=load, laws_reg=laws_reg)
    if not reg:
        return []
    raw = reg.get("theory_domains")
    return deepcopy(list(raw)) if isinstance(raw, list) else []


def theory_domain_to_capabilities(
    root: Path | str,
    load=None,
    *,
    laws_reg: dict | None = None,
) -> dict[str, list[str]]:
    """Map each canonical theory domain ID in ``laws.json`` to its capability IDs."""
    out: dict[str, list[str]] = {}
    for domain in theory_domains_list(root, load=load, laws_reg=laws_reg):
        out[domain["id"]] = list(domain.get("capabilities") or [])
    return out


def law_to_capabilities(
    root: Path | str,
    load=None,
    *,
    laws_reg: dict | None = None,
) -> dict[str, list[str]]:
    """Map top-level law IDs and sub-law IDs from ``laws.json`` to bound capability IDs.

    Cleanly returns ``{}`` for schema v1/v2 registries without capability bindings.
    """
    reg = _resolve_laws_reg(root, load=load, laws_reg=laws_reg)
    if not reg:
        return {}
    out: dict[str, list[str]] = {}
    for law in reg.get("laws") or ():
        law_caps: list[str] = []
        seen_law: set[str] = set()
        for cid in law.get("capabilities") or ():
            if cid not in seen_law:
                seen_law.add(cid)
                law_caps.append(cid)
        for sub in law.get("sub_laws") or ():
            sub_caps = list(sub.get("capabilities") or ())
            if sub_caps:
                out[sub["id"]] = sub_caps
                for cid in sub_caps:
                    if cid not in seen_law:
                        seen_law.add(cid)
                        law_caps.append(cid)
        if law_caps:
            out[law["id"]] = law_caps
    return out


def capability_to_laws(
    root: Path | str,
    load=None,
    *,
    laws_reg: dict | None = None,
    cap_reg: dict | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Invert ``laws.json`` bindings into ``cap_id -> {laws, sub_laws, principles, theory_domains}``.

    Every list preserves ``laws.json`` declaration order.
    """
    lreg = _resolve_laws_reg(root, load=load, laws_reg=laws_reg)
    creg = _resolve_cap_reg(root, load=load, cap_reg=cap_reg)

    mapping: dict[str, dict[str, list[str]]] = {}
    if creg:
        for cap in creg.get("capabilities") or ():
            mapping[cap["id"]] = {
                "laws": [],
                "sub_laws": [],
                "principles": [],
                "theory_domains": [],
            }

    def _slot(cid: str) -> dict[str, list[str]]:
        if cid not in mapping:
            mapping[cid] = {
                "laws": [],
                "sub_laws": [],
                "principles": [],
                "theory_domains": [],
            }
        return mapping[cid]

    if lreg:
        for law in lreg.get("laws") or ():
            law_id = law["id"]
            for cid in law.get("capabilities") or ():
                slot = _slot(cid)
                if law_id not in slot["laws"]:
                    slot["laws"].append(law_id)
            for sub in law.get("sub_laws") or ():
                sub_id = sub["id"]
                for cid in sub.get("capabilities") or ():
                    slot = _slot(cid)
                    if law_id not in slot["laws"]:
                        slot["laws"].append(law_id)
                    if sub_id not in slot["sub_laws"]:
                        slot["sub_laws"].append(sub_id)
        for principle in lreg.get("principles") or ():
            pid = principle["id"]
            for cid in principle.get("capabilities") or ():
                slot = _slot(cid)
                if pid not in slot["principles"]:
                    slot["principles"].append(pid)
        for domain in lreg.get("theory_domains") or ():
            did = domain["id"]
            for cid in domain.get("capabilities") or ():
                slot = _slot(cid)
                if did not in slot["theory_domains"]:
                    slot["theory_domains"].append(did)

    return mapping


def deduce_task_laws(
    root: Path | str,
    capabilities_block: dict | None,
    *,
    laws_reg: dict | None = None,
) -> dict[str, list[str]]:
    """Deduce laws, sub-laws, principles, and theory domains purely from a task's capabilities.

    All returned lists follow ``laws.json`` declaration order. ``exercised_*`` lists
    are strictly disjoint from ``isolated_*`` lists so each pair partitions ``all_*``
    (or ``principles`` / ``theory_domains``). Gracefully returns empty lists when
    ``capabilities_block`` is ``None``/empty or ``laws.json`` has no capability bindings.
    """
    empty: dict[str, list[str]] = {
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
    if not capabilities_block or not isinstance(capabilities_block, dict):
        return empty
    iso_caps = set(capabilities_block.get("isolates") or ())
    exe_caps = set(capabilities_block.get("exercises") or ())
    if not iso_caps and not exe_caps:
        return empty

    reg = _resolve_laws_reg(root, laws_reg=laws_reg)
    if not reg:
        return empty

    isolated_laws: list[str] = []
    exercised_laws: list[str] = []
    isolated_sub_laws: list[str] = []
    exercised_sub_laws: list[str] = []
    all_laws: list[str] = []
    all_sub_laws: list[str] = []

    for law in reg.get("laws") or ():
        law_id = law["id"]
        direct_caps = set(law.get("capabilities") or ())
        law_iso = bool(direct_caps & iso_caps)
        law_exe = bool(direct_caps & exe_caps)

        for sub in law.get("sub_laws") or ():
            sub_id = sub["id"]
            sub_caps = set(sub.get("capabilities") or ())
            if sub_caps & iso_caps:
                isolated_sub_laws.append(sub_id)
                all_sub_laws.append(sub_id)
                law_iso = True
            elif sub_caps & exe_caps:
                exercised_sub_laws.append(sub_id)
                all_sub_laws.append(sub_id)
                law_exe = True

        if law_iso:
            isolated_laws.append(law_id)
            all_laws.append(law_id)
        elif law_exe:
            exercised_laws.append(law_id)
            all_laws.append(law_id)

    principles: list[str] = []
    isolated_principles: list[str] = []
    exercised_principles: list[str] = []
    for principle in reg.get("principles") or ():
        pid = principle["id"]
        p_caps = set(principle.get("capabilities") or ())
        if p_caps & iso_caps:
            isolated_principles.append(pid)
            principles.append(pid)
        elif p_caps & exe_caps:
            exercised_principles.append(pid)
            principles.append(pid)

    theory_domains: list[str] = []
    isolated_theory_domains: list[str] = []
    exercised_theory_domains: list[str] = []
    for domain in reg.get("theory_domains") or ():
        did = domain["id"]
        d_caps = set(domain.get("capabilities") or ())
        if d_caps & iso_caps:
            isolated_theory_domains.append(did)
            theory_domains.append(did)
        elif d_caps & exe_caps:
            exercised_theory_domains.append(did)
            theory_domains.append(did)

    return {
        "isolated_laws": isolated_laws,
        "exercised_laws": exercised_laws,
        "isolated_sub_laws": isolated_sub_laws,
        "exercised_sub_laws": exercised_sub_laws,
        "all_laws": all_laws,
        "all_sub_laws": all_sub_laws,
        "principles": principles,
        "isolated_principles": isolated_principles,
        "exercised_principles": exercised_principles,
        "theory_domains": theory_domains,
        "isolated_theory_domains": isolated_theory_domains,
        "exercised_theory_domains": exercised_theory_domains,
    }


def deduce_law_experiments(
    root: Path | str,
    task_capabilities_by_id: dict[str, dict | None],
    *,
    laws_reg: dict | None = None,
    cap_reg: dict | None = None,
) -> dict:
    """Deduce per-law, per-sub-law, per-principle, per-theory-domain, and per-capability coverage.

    Every entry in ``by_law``, ``by_sub_law``, ``by_principle``, ``by_theory_domain``,
    and ``by_capability`` is ``{"isolates": [...], "exercises": [...]}`` (disjoint, sorted task IDs).
    Also surfaces ``unisolated_capabilities`` (0-isolated blind spots),
    ``unexercised_capabilities`` (0-isolated and 0-exercised), and
    ``compound_multi_law_tasks`` (tasks spanning >= 2 distinct top-level laws).
    """
    lreg = _resolve_laws_reg(root, laws_reg=laws_reg)
    creg = _resolve_cap_reg(root, cap_reg=cap_reg)

    by_law: dict[str, dict[str, list[str]]] = {}
    by_sub_law: dict[str, dict[str, list[str]]] = {}
    by_principle: dict[str, dict[str, list[str]]] = {}
    by_theory_domain: dict[str, dict[str, list[str]]] = {}
    by_capability: dict[str, dict[str, list[str]]] = {}

    if creg:
        for cap in creg.get("capabilities") or ():
            by_capability[cap["id"]] = {"isolates": [], "exercises": []}

    if lreg:
        for law in lreg.get("laws") or ():
            by_law[law["id"]] = {"isolates": [], "exercises": []}
            for cid in law.get("capabilities") or ():
                by_capability.setdefault(cid, {"isolates": [], "exercises": []})
            for sub in law.get("sub_laws") or ():
                by_sub_law[sub["id"]] = {"isolates": [], "exercises": []}
                for cid in sub.get("capabilities") or ():
                    by_capability.setdefault(cid, {"isolates": [], "exercises": []})
        for principle in lreg.get("principles") or ():
            by_principle[principle["id"]] = {"isolates": [], "exercises": []}
            for cid in principle.get("capabilities") or ():
                by_capability.setdefault(cid, {"isolates": [], "exercises": []})
        for domain in lreg.get("theory_domains") or ():
            by_theory_domain[domain["id"]] = {"isolates": [], "exercises": []}
            for cid in domain.get("capabilities") or ():
                by_capability.setdefault(cid, {"isolates": [], "exercises": []})

    compound_multi_law_tasks: list[str] = []

    for task_id in sorted(task_capabilities_by_id):
        block = task_capabilities_by_id[task_id]
        if not block or not isinstance(block, dict):
            continue
        iso_caps = list(block.get("isolates") or ())
        exe_caps = list(block.get("exercises") or ())
        iso_set = set(iso_caps)

        for cid in iso_caps:
            slot = by_capability.setdefault(cid, {"isolates": [], "exercises": []})
            if task_id not in slot["isolates"]:
                slot["isolates"].append(task_id)
        for cid in exe_caps:
            if cid in iso_set:
                continue
            slot = by_capability.setdefault(cid, {"isolates": [], "exercises": []})
            if task_id not in slot["exercises"] and task_id not in slot["isolates"]:
                slot["exercises"].append(task_id)

        deduced = deduce_task_laws(root, block, laws_reg=lreg)
        for law_id in deduced["isolated_laws"]:
            by_law[law_id]["isolates"].append(task_id)
        for law_id in deduced["exercised_laws"]:
            by_law[law_id]["exercises"].append(task_id)
        for sub_id in deduced["isolated_sub_laws"]:
            by_sub_law[sub_id]["isolates"].append(task_id)
        for sub_id in deduced["exercised_sub_laws"]:
            by_sub_law[sub_id]["exercises"].append(task_id)
        for pid in deduced["isolated_principles"]:
            by_principle[pid]["isolates"].append(task_id)
        for pid in deduced["exercised_principles"]:
            by_principle[pid]["exercises"].append(task_id)
        for did in deduced["isolated_theory_domains"]:
            by_theory_domain[did]["isolates"].append(task_id)
        for did in deduced["exercised_theory_domains"]:
            by_theory_domain[did]["exercises"].append(task_id)

        if len(deduced["all_laws"]) >= 2:
            compound_multi_law_tasks.append(task_id)

    unisolated_capabilities = [
        cid for cid, entry in by_capability.items() if not entry["isolates"]
    ]
    unexercised_capabilities = [
        cid
        for cid, entry in by_capability.items()
        if not entry["isolates"] and not entry["exercises"]
    ]

    return {
        "by_law": by_law,
        "by_sub_law": by_sub_law,
        "by_principle": by_principle,
        "by_theory_domain": by_theory_domain,
        "by_capability": by_capability,
        "unisolated_capabilities": unisolated_capabilities,
        "unexercised_capabilities": unexercised_capabilities,
        "compound_multi_law_tasks": compound_multi_law_tasks,
    }


def load_task_sidecars(root: Path, load=None) -> dict[str, tuple[dict, str]]:
    """Key editorial records by their canonical base-task filename."""
    docs = {}
    for path in sorted((root / TASK_DOCUMENTATION_DIR).glob("*.json")):
        relative = path.relative_to(root)
        doc = load(relative) if load else read_json(path)
        if not isinstance(doc, dict) or doc.get("task_id", path.stem) != path.stem:
            raise ValueError(f"{relative}: task_id must match the filename {path.stem!r}")
        docs[path.stem] = (doc, relative.as_posix())
    return docs


def evaluation_rows(evaluation):
    """Readable bounds from the declaration, without an invented combined score."""
    rows = [(name, op, bound) for name, op, bound in evaluation.get("thresholds", [])]
    for name, bound in evaluation.get("coverage_thresholds", {}).items():
        op = ">=" if name.startswith("min_") else "<=" if name.startswith("max_") else "=="
        rows.append(("coverage." + name, op, bound))
    rows += [("accuracy." + name, "<=", bound) for name, bound in evaluation.get("accuracy_limits", {}).items()]
    return rows


def isolation_metric_bindings(doc: dict, task: dict) -> dict:
    """Resolve isolation witnesses to their declared numerical or clock-parity gates."""
    raw = doc.get("isolation_metrics", {})
    label = f"task {task['id']} isolation_metrics"
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be an object")
    isolates = (doc.get("capabilities") or {}).get("isolates", [])
    if not raw:
        return {}
    evaluation = task.get("evaluation", {})
    gates = {}
    for name, op, bound in evaluation_rows(evaluation):
        gates.setdefault(name, []).append([name, op, bound])
    if evaluation.get("kind") == "clockfree_parity":
        for condition in evaluation.get("conditions", []):
            name = f"parity.{condition}"
            gates[name] = [[name, "==", "exact state hash"]]
    resolved = {}
    for cid, names in raw.items():
        if cid not in isolates:
            raise ValueError(f"{label}: {cid!r} is not an isolated capability")
        metrics = _validate_string_list(names, f"{label}.{cid}")
        missing = sorted(set(metrics) - gates.keys())
        if missing:
            raise ValueError(f"{label}.{cid}: missing declared gate metrics {missing}")
        resolved[cid] = [row for name in metrics for row in gates[name]]
    return resolved


def audit_task_capability_law_alignment(
    root: Path | str,
    *,
    require_all_annotated: bool = False,
) -> dict:
    """Join declared base tasks, effective annotations, operational laws and theory."""
    root = Path(root)
    cap_reg = load_capabilities(root)
    if cap_reg is None:
        raise ValueError(f"missing capabilities registry at {root / CAPABILITIES_REGISTRY}")
    valid_cap_ids = [cap["id"] for cap in cap_reg["capabilities"]]
    valid_cap_set = set(valid_cap_ids)

    lreg = laws_registry.load_laws(root)
    if lreg is None:
        raise ValueError(f"missing laws registry at {root / laws_registry.LAWS_REGISTRY}")

    top_law_set = {law["id"] for law in lreg["laws"]}
    parent_of: dict[str, str] = {}
    for law in lreg["laws"]:
        for sub in law["sub_laws"]:
            parent_of[sub["id"]] = law["id"]

    sidecars = load_task_sidecars(root)
    tasks = {}
    for path in sorted((root / "configs/forge/tasks").glob("*.json")):
        task = read_json(path)
        if task.get("id") != path.stem:
            raise ValueError(f"{path}: base task id must match the filename")
        tasks[task["id"]] = task
    orphans = sorted(sidecars.keys() - tasks.keys())
    if orphans:
        raise ValueError(f"task documentation without a declared base task: {orphans}")
    if not tasks:
        raise ValueError("no declared Forge base tasks to audit")

    task_caps: dict[str, dict | None] = {}
    unannotated_tasks: list[str] = []
    aligned_tasks: list[str] = []
    divergent_tasks: dict[str, dict] = {}
    by_task = {}
    unbound_pairs = {}

    for task_id, task in tasks.items():
        sidecar, _ = sidecars.get(task_id, ({}, None))
        doc = {**sidecar, **task.get("documentation", {}), "task_id": task_id}
        cap_block = validate_task_capabilities(
            doc, valid_cap_set, required=require_all_annotated
        )
        task_caps[task_id] = cap_block
        deduced = deduce_task_laws(root, cap_block, laws_reg=lreg)
        metric_bindings = isolation_metric_bindings(doc, task)
        by_task[task_id] = {
            "capabilities": cap_block,
            "theory": deduced,
            "isolation_metrics": metric_bindings,
        }
        if cap_block is None:
            unannotated_tasks.append(task_id)
            continue

        missing = sorted(set(cap_block["isolates"]) - metric_bindings.keys())
        if missing:
            unbound_pairs[task_id] = missing

        deduced_top = set(deduced["all_laws"])
        deduced_sub = set(deduced["all_sub_laws"])

        legacy_raw = list(doc.get("laws") or ())
        legacy_top: set[str] = set()
        legacy_sub: set[str] = set()
        for tag in legacy_raw:
            if tag in top_law_set:
                legacy_top.add(tag)
            elif tag in parent_of:
                legacy_sub.add(tag)
                legacy_top.add(parent_of[tag])
            else:
                for resolved in laws_registry.resolve_law_id(root, tag):
                    if resolved in top_law_set:
                        legacy_top.add(resolved)
                    elif resolved in parent_of:
                        legacy_sub.add(resolved)
                        legacy_top.add(parent_of[resolved])

        added_laws = sorted(deduced_top - legacy_top)
        dropped_laws = sorted(legacy_top - deduced_top)
        added_sub_laws = sorted(deduced_sub - legacy_sub)
        dropped_sub_laws = sorted(legacy_sub - deduced_sub)
        if added_laws or dropped_laws or added_sub_laws or dropped_sub_laws:
            divergent_tasks[task_id] = {
                "legacy_laws": sorted(legacy_top),
                "deduced_laws": deduced["all_laws"],
                "legacy_sub_laws": sorted(legacy_sub),
                "deduced_sub_laws": deduced["all_sub_laws"],
                "added_laws": added_laws,
                "dropped_laws": dropped_laws,
                "added_sub_laws": added_sub_laws,
                "dropped_sub_laws": dropped_sub_laws,
                "deduced_principles": deduced["principles"],
            }
        else:
            aligned_tasks.append(task_id)

    coverage = deduce_law_experiments(root, task_caps, laws_reg=lreg, cap_reg=cap_reg)
    bindings = capability_to_laws(root, laws_reg=lreg, cap_reg=cap_reg)
    crosswalk = {}
    for domain in lreg.get("theory_domains", []):
        via_caps = {lid for cid in domain["capabilities"]
                    for key in ("laws", "sub_laws") for lid in bindings[cid][key]}
        declared = set(domain["operational_laws"])
        if declared != via_caps:
            crosswalk[domain["id"]] = {"only_via_capabilities": sorted(via_caps - declared),
                                       "only_direct": sorted(declared - via_caps)}
    law_caps = law_to_capabilities(root, laws_reg=lreg)
    isolated_edges = sum(len((block or {}).get("isolates", [])) for block in task_caps.values())
    summary = {
        "scope": "declared_base_tasks",
        "tasks": len(tasks),
        "annotated_tasks": len(tasks) - len(unannotated_tasks),
        "unannotated_tasks": unannotated_tasks,
        "capabilities": len(valid_cap_ids),
        "laws": len(top_law_set),
        "sub_laws": len(parent_of),
        "theory_domains": len(coverage["by_theory_domain"]),
        "principles": len(coverage["by_principle"]),
        "isolating_task_capability_pairs": isolated_edges,
        "unbound_isolation_pairs": unbound_pairs,
        "pairs_with_declared_isolation_metrics": sum(len(t["isolation_metrics"]) for t in by_task.values()),
        "exercise_only_tasks": sum(bool(b) and not b["isolates"] for b in task_caps.values()),
        "multi_law_tasks": len(coverage["compound_multi_law_tasks"]),
        "legacy_tag_differences": len(divergent_tasks),
        "unisolated_capabilities": coverage["unisolated_capabilities"],
        "unexercised_capabilities": coverage["unexercised_capabilities"],
        "capabilities_without_theory_bindings": [cid for cid, edges in bindings.items() if not any(edges.values())],
        "laws_without_capabilities": sorted((top_law_set | parent_of.keys()) - law_caps.keys()),
        "domain_crosswalk_differences": crosswalk,
    }
    return {
        "summary": summary,
        "by_task": by_task,
        "theory_by_capability": bindings,
        "total_tasks": len(tasks),
        "annotated_tasks": summary["annotated_tasks"],
        "unannotated_tasks": unannotated_tasks,
        "aligned_tasks": aligned_tasks,
        "divergent_tasks": divergent_tasks,
        "coverage": coverage,
    }
