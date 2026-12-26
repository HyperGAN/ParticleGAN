"""Editable-install and shadow-import hygiene checks for ParticleGAN.

Inspects the active Python runtime to verify where ``import particlegan``
resolves, whether ``unified_v22`` and downstream trainer APIs are exposed,
and whether stale wheels, duplicate distributions, stray ``PYTHONPATH``
entries, or multiple PEP 660 editable finders are causing shadow-import
collisions.

Run via CLI::

    particlegan-doctor
    python -m particlegan.install_hygiene --json --require-recipe unified_v22
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import re
import sys
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import url2pathname

TOP_LEVEL_REQUIRED_SYMBOLS: tuple[str, ...] = (
    "DEFAULT_RECIPE",
    "GANTrainer",
    "ParticlePrior",
    "Recipe",
    "UnifiedV22CriticAdam",
    "UnifiedV22CriticPenalty",
    "UnifiedV22GANLoss",
    "UnifiedV22Optimizer",
    "UnifiedV22PriorRegularizer",
    "bind_formulation_records",
    "bind_unified_v22_record",
    "get_recipe",
    "get_recipe_fields",
)

UNIFIED_V22_REQUIRED_SYMBOLS: tuple[str, ...] = (
    "UnifiedV22CriticAdam",
    "UnifiedV22CriticPenalty",
    "UnifiedV22GANLoss",
    "UnifiedV22Optimizer",
    "UnifiedV22PriorRegularizer",
    "_attach_unified_v22_critic_hook",
    "bind_unified_v22_record",
)

RECIPE_REQUIRED_METHODS: tuple[str, ...] = (
    "apply_prior_policy",
    "make_critic_optimizer",
    "make_critic_penalty",
    "make_loss",
    "make_optimizers",
    "make_prior",
    "make_prior_regularizer",
)

CONSTRAINT_GEOMETRY_REQUIRED_SYMBOLS: tuple[str, ...] = (
    "constraint_geometry_backward",
)


class InstallHygieneError(RuntimeError):
    """Raised when ParticleGAN environment hygiene checks fail closed."""

    def __init__(self, message: str, report: InstallHygieneReport) -> None:
        super().__init__(message)
        self.report = report


@dataclass(frozen=True)
class DistributionInfo:
    """Installed ``particlegan`` distribution metadata visible on ``sys.path``."""

    name: str
    version: str
    metadata_path: str
    editable: bool
    direct_url: str | None
    editable_root: str | None


@dataclass(frozen=True)
class EditableFinderInfo:
    """PEP 660 setuptools editable finder registered on ``sys.meta_path``."""

    module_name: str
    finder_file: str | None
    mapping: dict[str, str]


@dataclass(frozen=True)
class CandidateLocation:
    """A candidate ``particlegan/__init__.py`` path visible during import."""

    package_file: str
    source: str
    entry: str
    exists: bool


@dataclass(frozen=True)
class HygieneFinding:
    """Structured error or warning reported by the hygiene check."""

    code: str
    severity: str
    message: str
    details: dict[str, Any]


@dataclass(frozen=True)
class InstallHygieneReport:
    """Full diagnostic report for the active ParticleGAN installation."""

    python_executable: str
    package_file: str | None
    package_dir: str | None
    import_root: str | None
    checkout_version: str | None
    default_recipe: str | None
    required_recipe: str | None
    required_recipe_ok: bool
    downstream_apis_ok: bool
    distributions: tuple[DistributionInfo, ...]
    editable_finders: tuple[EditableFinderInfo, ...]
    candidate_locations: tuple[CandidateLocation, ...]
    pythonpath_particlegan_entries: tuple[str, ...]
    errors: tuple[HygieneFinding, ...]
    warnings: tuple[HygieneFinding, ...]
    remediation: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors

    def is_ok(self, *, strict: bool = False) -> bool:
        return not self.errors and (not strict or not self.warnings)

    def to_dict(self, *, strict: bool = False) -> dict[str, Any]:
        payload = asdict(self)
        payload["ok"] = self.is_ok(strict=strict)
        return payload


def _normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _canonical_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _file_url_to_path(url: str | None) -> Path | None:
    if not url:
        return None
    parsed = urlparse(url)
    if parsed.scheme != "file":
        return None
    raw_path = url2pathname(parsed.path)
    if parsed.netloc and parsed.netloc not in ("", "localhost"):
        raw_path = f"//{parsed.netloc}{raw_path}"
    return _canonical_path(raw_path)


def _parse_version_tuple(version: str) -> tuple[int, ...]:
    match = re.match(r"^\s*(\d+(?:\.\d+)*)", version)
    if not match:
        raise ValueError(f"Unparseable version string: {version!r}")
    return tuple(int(part) for part in match.group(1).split("."))


def _read_checkout_version(import_root: Path | None) -> str | None:
    if import_root is None:
        return None
    pyproject = import_root / "pyproject.toml"
    if not pyproject.is_file():
        return None
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    project = data.get("project")
    if not isinstance(project, dict):
        return None
    name = project.get("name")
    version = project.get("version")
    if isinstance(name, str) and _normalize_dist_name(name) == "particlegan" and isinstance(version, str):
        return version
    return None


def _collect_distributions(
    search_path: Sequence[str] | None = None,
) -> list[DistributionInfo]:
    dists = (
        importlib.metadata.distributions(path=list(search_path))
        if search_path is not None
        else importlib.metadata.distributions()
    )
    results: list[DistributionInfo] = []
    seen_paths: set[str] = set()
    for dist in dists:
        meta_name = dist.metadata.get("Name") if dist.metadata is not None else None
        if not meta_name or _normalize_dist_name(meta_name) != "particlegan":
            continue
        raw_path = getattr(dist, "_path", None)
        meta_path_str = str(_canonical_path(raw_path)) if raw_path is not None else "<unknown>"
        if meta_path_str in seen_paths:
            continue
        seen_paths.add(meta_path_str)

        editable = False
        direct_url: str | None = None
        editable_root: str | None = None
        direct_url_text = dist.read_text("direct_url.json")
        if direct_url_text:
            try:
                payload = json.loads(direct_url_text)
            except ValueError:
                payload = None
            if isinstance(payload, dict):
                raw_url = payload.get("url")
                if isinstance(raw_url, str):
                    direct_url = raw_url
                dir_info = payload.get("dir_info")
                if isinstance(dir_info, dict) and bool(dir_info.get("editable")):
                    editable = True
                    resolved_root = _file_url_to_path(direct_url)
                    if resolved_root is not None:
                        editable_root = str(resolved_root)

        results.append(
            DistributionInfo(
                name=meta_name,
                version=str(dist.version),
                metadata_path=meta_path_str,
                editable=editable,
                direct_url=direct_url,
                editable_root=editable_root,
            )
        )
    return results


def _collect_editable_finders(
    meta_path: Sequence[Any] | None = None,
    modules: Mapping[str, Any] | None = None,
) -> list[EditableFinderInfo]:
    active_meta_path = sys.meta_path if meta_path is None else meta_path
    active_modules = sys.modules if modules is None else modules
    results: list[EditableFinderInfo] = []
    seen: set[tuple[str, str | None]] = set()
    for finder in active_meta_path:
        mod_name = getattr(finder, "__module__", "") or ""
        mod = active_modules.get(mod_name)
        raw_mapping = getattr(mod, "MAPPING", None) if mod is not None else None
        if raw_mapping is None:
            raw_mapping = getattr(finder, "MAPPING", None)
        mapping_dict: dict[str, str] = {}
        if isinstance(raw_mapping, Mapping):
            mapping_dict = {str(k): str(v) for k, v in raw_mapping.items()}
        is_pg_finder = (
            "particlegan" in mapping_dict
            or ("editable" in mod_name.lower() and "particlegan" in mod_name.lower())
        )
        if not is_pg_finder:
            continue
        raw_file = getattr(mod, "__file__", None) if mod is not None else None
        finder_file = str(_canonical_path(raw_file)) if raw_file else None
        key = (mod_name, finder_file)
        if key in seen:
            continue
        seen.add(key)
        results.append(
            EditableFinderInfo(
                module_name=mod_name or repr(finder),
                finder_file=finder_file,
                mapping=mapping_dict,
            )
        )
    return results


def _collect_candidate_locations(
    search_path: Sequence[str],
    editable_finders: Sequence[EditableFinderInfo],
    *,
    cwd: Path,
) -> list[CandidateLocation]:
    candidates: list[CandidateLocation] = []
    seen_entries: set[tuple[str, str]] = set()
    for raw_entry in search_path:
        base = cwd if raw_entry == "" else Path(raw_entry)
        try:
            resolved_base = _canonical_path(base)
        except OSError:
            continue
        candidate = resolved_base / "particlegan" / "__init__.py"
        if candidate.is_file():
            resolved_file = str(candidate.resolve())
            label = "<cwd>" if raw_entry == "" else raw_entry
            key = (resolved_file, f"sys.path:{label}")
            if key not in seen_entries:
                seen_entries.add(key)
                candidates.append(
                    CandidateLocation(
                        package_file=resolved_file,
                        source="sys.path",
                        entry=label,
                        exists=True,
                    )
                )

    for finder in editable_finders:
        mapped = finder.mapping.get("particlegan")
        if not mapped:
            continue
        candidate = Path(mapped) / "__init__.py"
        exists = candidate.is_file()
        resolved_file = str(candidate.resolve()) if exists else str(candidate)
        key = (resolved_file, f"editable_finder:{finder.module_name}")
        if key not in seen_entries:
            seen_entries.add(key)
            candidates.append(
                CandidateLocation(
                    package_file=resolved_file,
                    source="editable_finder",
                    entry=finder.module_name,
                    exists=exists,
                )
            )
    return candidates


def _scan_pythonpath(environ: Mapping[str, str]) -> list[str]:
    raw = environ.get("PYTHONPATH", "")
    hits: list[str] = []
    seen: set[str] = set()
    for part in raw.split(os.pathsep):
        if not part:
            continue
        try:
            resolved = _canonical_path(part)
        except OSError:
            continue
        if (resolved / "particlegan" / "__init__.py").is_file():
            text = str(resolved)
            if text not in seen:
                seen.add(text)
                hits.append(text)
    return hits


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _build_remediation(
    *,
    errors: Sequence[HygieneFinding],
    warnings: Sequence[HygieneFinding],
    expected_root: Path | None,
    import_root: Path | None,
) -> list[str]:
    if not errors and not warnings:
        return []
    codes = {f.code for f in (*errors, *warnings)}
    target = str(expected_root or import_root or "/path/to/ParticleGAN")
    steps: list[str] = []
    if codes & {
        "multiple_distributions",
        "duplicate_editable_finders",
        "shadow_import_collision",
        "editable_target_mismatch",
        "broken_editable_finder",
    }:
        steps.append("python -m pip uninstall -y particlegan")
        steps.append(
            "Verify no stale 'particlegan' directory, '.pth', or '*.dist-info' remains in site-packages or user/base site-packages."
        )
    if codes & {
        "stale_distribution_metadata",
        "no_distribution_metadata",
        "editable_target_mismatch",
        "expected_root_mismatch",
        "multiple_distributions",
        "duplicate_editable_finders",
        "shadow_import_collision",
        "broken_editable_finder",
        "missing_required_recipe",
        "missing_required_symbol",
        "version_below_minimum",
    }:
        steps.append(f"python -m pip install --no-build-isolation --no-deps -e {target}")
    if "manual_pythonpath_override" in codes or "shadow_import_collision" in codes:
        steps.append(
            f"cd /tmp && env -u PYTHONPATH particlegan-doctor --expected-root {target} --require-recipe unified_v22"
        )
    return steps


def inspect_particlegan_environment(
    *,
    expected_root: str | Path | None = None,
    required_recipe: str | None = "unified_v22",
    min_version: str | None = None,
    check_downstream_apis: bool = True,
    sys_path: Sequence[str] | None = None,
    meta_path: Sequence[Any] | None = None,
    modules: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    distributions: Sequence[DistributionInfo] | None = None,
    particlegan_module: Any | None = None,
) -> InstallHygieneReport:
    """Inspect the active ParticleGAN import, metadata, and shadow-import state."""
    active_sys_path = list(sys.path if sys_path is None else sys_path)
    active_environ = os.environ if environ is None else environ
    active_cwd = _canonical_path(Path.cwd() if cwd is None else cwd)
    resolved_expected = _canonical_path(expected_root) if expected_root is not None else None

    errors: list[HygieneFinding] = []
    warnings: list[HygieneFinding] = []

    pg_mod = particlegan_module
    if pg_mod is None:
        try:
            pg_mod = importlib.import_module("particlegan")
        except (ImportError, SyntaxError, OSError, RuntimeError, AttributeError) as exc:
            errors.append(
                HygieneFinding(
                    code="import_failed",
                    severity="error",
                    message=f"Failed to import 'particlegan': {exc}",
                    details={"exception_type": type(exc).__name__},
                )
            )

    package_file: Path | None = None
    package_dir: Path | None = None
    import_root: Path | None = None
    default_recipe: str | None = None
    if pg_mod is not None:
        raw_file = getattr(pg_mod, "__file__", None)
        if raw_file:
            package_file = _canonical_path(raw_file)
            package_dir = package_file.parent
            import_root = package_dir.parent
        else:
            errors.append(
                HygieneFinding(
                    code="missing_package_file",
                    severity="error",
                    message="Imported 'particlegan' module has no __file__ (namespace or broken package).",
                    details={},
                )
            )
        raw_default = getattr(pg_mod, "DEFAULT_RECIPE", None)
        if isinstance(raw_default, str):
            default_recipe = raw_default

    checkout_version = _read_checkout_version(import_root)

    dist_list = (
        list(distributions)
        if distributions is not None
        else _collect_distributions(search_path=active_sys_path if sys_path is not None else None)
    )
    finder_list = _collect_editable_finders(meta_path=meta_path, modules=modules)
    candidate_list = _collect_candidate_locations(active_sys_path, finder_list, cwd=active_cwd)
    pythonpath_hits = _scan_pythonpath(active_environ)

    # 1. Required recipe verification.
    required_recipe_ok = required_recipe is None
    resolved_recipe_obj: Any = None
    if required_recipe is not None and pg_mod is not None:
        get_recipe_fn = getattr(pg_mod, "get_recipe", None)
        if not callable(get_recipe_fn):
            errors.append(
                HygieneFinding(
                    code="missing_required_recipe",
                    severity="error",
                    message="Imported 'particlegan' does not expose callable get_recipe().",
                    details={"required_recipe": required_recipe},
                )
            )
        else:
            try:
                resolved_recipe_obj = get_recipe_fn(required_recipe)
            except (KeyError, ValueError, TypeError, ImportError, RuntimeError, AttributeError) as exc:
                errors.append(
                    HygieneFinding(
                        code="missing_required_recipe",
                        severity="error",
                        message=f"get_recipe({required_recipe!r}) failed: {exc}",
                        details={"required_recipe": required_recipe, "exception_type": type(exc).__name__},
                    )
                )
            else:
                if required_recipe == "unified_v22":
                    mismatches = {}
                    for attr, want in (
                        ("critic_formulation", "unified_v22"),
                        ("optimizer_family", "unified_v22_equil"),
                        ("prior_regularizer", "unified_v22"),
                    ):
                        got = getattr(resolved_recipe_obj, attr, None)
                        if got != want:
                            mismatches[attr] = {"expected": want, "actual": got}
                    if mismatches:
                        errors.append(
                            HygieneFinding(
                                code="invalid_recipe_contract",
                                severity="error",
                                message="Resolved 'unified_v22' recipe does not match expected formulation fields.",
                                details={"mismatches": mismatches},
                            )
                        )
                    else:
                        required_recipe_ok = True
                else:
                    required_recipe_ok = True

    # 2. Downstream DualCriticRLTrainer & unified_v22 API surface + split-brain check.
    downstream_apis_ok = True
    if check_downstream_apis and pg_mod is not None:
        missing_symbols: list[str] = []
        for sym in TOP_LEVEL_REQUIRED_SYMBOLS:
            if not hasattr(pg_mod, sym):
                missing_symbols.append(f"particlegan.{sym}")

        if resolved_recipe_obj is not None:
            for meth in RECIPE_REQUIRED_METHODS:
                if not callable(getattr(resolved_recipe_obj, meth, None)):
                    missing_symbols.append(f"Recipe.{meth}")

        for submod_name, expected_syms in (
            ("particlegan._unified_v22", UNIFIED_V22_REQUIRED_SYMBOLS),
            ("particlegan.optim.constraint_geometry", CONSTRAINT_GEOMETRY_REQUIRED_SYMBOLS),
        ):
            try:
                submod = importlib.import_module(submod_name)
            except (ImportError, SyntaxError, OSError, RuntimeError, AttributeError) as exc:
                downstream_apis_ok = False
                missing_symbols.append(f"{submod_name} (import error: {exc})")
                continue
            sub_file = getattr(submod, "__file__", None)
            if sub_file and package_dir is not None:
                resolved_sub = _canonical_path(sub_file)
                if not _is_within(resolved_sub, package_dir):
                    downstream_apis_ok = False
                    errors.append(
                        HygieneFinding(
                            code="split_brain_submodule",
                            severity="error",
                            message=(
                                f"Submodule {submod_name!r} resolved to {resolved_sub}, "
                                f"outside active particlegan package dir {package_dir}."
                            ),
                            details={
                                "submodule": submod_name,
                                "submodule_file": str(resolved_sub),
                                "package_dir": str(package_dir),
                            },
                        )
                    )
            for sym in expected_syms:
                if not hasattr(submod, sym):
                    missing_symbols.append(f"{submod_name}.{sym}")

        if missing_symbols:
            downstream_apis_ok = False
            errors.append(
                HygieneFinding(
                    code="missing_required_symbol",
                    severity="error",
                    message=(
                        "Active 'particlegan' is missing required unified_v22 / downstream API symbols: "
                        + ", ".join(missing_symbols)
                    ),
                    details={"missing": missing_symbols},
                )
            )

    # 3. Distribution metadata hygiene.
    if not dist_list:
        warnings.append(
            HygieneFinding(
                code="no_distribution_metadata",
                severity="warning",
                message=(
                    "No installed 'particlegan' distribution metadata found on sys.path "
                    "(running from a raw checkout or PYTHONPATH without an editable install)."
                ),
                details={},
            )
        )
    elif len(dist_list) > 1:
        errors.append(
            HygieneFinding(
                code="multiple_distributions",
                severity="error",
                message=(
                    f"Found {len(dist_list)} 'particlegan' distributions on sys.path; "
                    "stale base/user site-packages or leftover .egg-info metadata can shadow the active install."
                ),
                details={
                    "distributions": [
                        {"version": d.version, "metadata_path": d.metadata_path, "editable_root": d.editable_root}
                        for d in dist_list
                    ]
                },
            )
        )

    active_dist = dist_list[0] if dist_list else None
    if active_dist is not None:
        if checkout_version is not None and active_dist.version != checkout_version:
            errors.append(
                HygieneFinding(
                    code="stale_distribution_metadata",
                    severity="error",
                    message=(
                        f"Installed distribution metadata version ({active_dist.version}) does not match "
                        f"checkout pyproject.toml version ({checkout_version}) at {import_root}."
                    ),
                    details={
                        "installed_version": active_dist.version,
                        "checkout_version": checkout_version,
                        "metadata_path": active_dist.metadata_path,
                        "import_root": str(import_root),
                    },
                )
            )
        if (
            active_dist.editable
            and active_dist.editable_root is not None
            and import_root is not None
            and _canonical_path(active_dist.editable_root) != import_root
        ):
            errors.append(
                HygieneFinding(
                    code="editable_target_mismatch",
                    severity="error",
                    message=(
                        f"Editable install direct_url points to {active_dist.editable_root}, "
                        f"but 'import particlegan' resolved to {import_root} ({package_file})."
                    ),
                    details={
                        "editable_root": active_dist.editable_root,
                        "import_root": str(import_root),
                        "package_file": str(package_file),
                    },
                )
            )

    # 4. Duplicate or broken PEP 660 editable finders.
    if len(finder_list) > 1:
        errors.append(
            HygieneFinding(
                code="duplicate_editable_finders",
                severity="error",
                message=(
                    f"Found {len(finder_list)} PEP 660 editable finders for 'particlegan' on sys.meta_path."
                ),
                details={
                    "finders": [
                        {
                            "module_name": f.module_name,
                            "finder_file": f.finder_file,
                            "particlegan": f.mapping.get("particlegan"),
                        }
                        for f in finder_list
                    ]
                },
            )
        )

    for cand in candidate_list:
        if cand.source == "editable_finder" and not cand.exists:
            errors.append(
                HygieneFinding(
                    code="broken_editable_finder",
                    severity="error",
                    message=(
                        f"PEP 660 editable finder {cand.entry!r} points to missing path {cand.package_file}."
                    ),
                    details={"finder": cand.entry, "package_file": cand.package_file},
                )
            )

    # 5. Shadow-import collision detection across sys.path and editable finders.
    distinct_files: list[str] = []
    if package_file is not None:
        distinct_files.append(str(package_file))
    for cand in candidate_list:
        if cand.exists and cand.package_file not in distinct_files:
            distinct_files.append(cand.package_file)

    if len(distinct_files) > 1:
        sys_path_files = {c.package_file for c in candidate_list if c.source == "sys.path" and c.exists}
        finder_files = {c.package_file for c in candidate_list if c.source == "editable_finder" and c.exists}
        shadowed_editable = bool(
            package_file is not None
            and str(package_file) in sys_path_files
            and finder_files
            and str(package_file) not in finder_files
        )
        reason = (
            " PathFinder (sys.path) runs before setuptools' PEP 660 _EditableFinder on sys.meta_path, "
            "so a wheel, cwd, or PYTHONPATH entry is shadowing the editable install."
            if shadowed_editable
            else ""
        )
        errors.append(
            HygieneFinding(
                code="shadow_import_collision",
                severity="error",
                message=(
                    f"Detected {len(distinct_files)} distinct 'particlegan' installations visible on "
                    f"sys.path/sys.meta_path; active import is {package_file}.{reason}"
                ),
                details={
                    "active_package_file": str(package_file) if package_file else None,
                    "distinct_package_files": distinct_files,
                    "shadowed_editable_finder": shadowed_editable,
                },
            )
        )

    # 6. Manual PYTHONPATH warning when redundant.
    if pythonpath_hits:
        warnings.append(
            HygieneFinding(
                code="manual_pythonpath_override",
                severity="warning",
                message=(
                    "PYTHONPATH contains 'particlegan' checkout path(s): "
                    + ", ".join(pythonpath_hits)
                    + ". Prefer a clean editable install without manual PYTHONPATH overrides."
                ),
                details={"entries": pythonpath_hits},
            )
        )

    # 7. Explicit expected_root and min_version checks.
    if resolved_expected is not None and import_root != resolved_expected:
        errors.append(
            HygieneFinding(
                code="expected_root_mismatch",
                severity="error",
                message=(
                    f"Expected 'particlegan' checkout root {resolved_expected}, "
                    f"but resolved to {import_root} ({package_file})."
                ),
                details={
                    "expected_root": str(resolved_expected),
                    "actual_import_root": str(import_root) if import_root else None,
                    "package_file": str(package_file) if package_file else None,
                },
            )
        )

    if min_version is not None:
        effective_version = active_dist.version if active_dist is not None else checkout_version
        if effective_version is None:
            errors.append(
                HygieneFinding(
                    code="version_below_minimum",
                    severity="error",
                    message=(
                        f"Required particlegan>={min_version}, but no distribution or checkout version was found."
                    ),
                    details={"min_version": min_version, "actual_version": None},
                )
            )
        else:
            try:
                actual_tuple = _parse_version_tuple(effective_version)
                min_tuple = _parse_version_tuple(min_version)
            except ValueError as exc:
                errors.append(
                    HygieneFinding(
                        code="version_below_minimum",
                        severity="error",
                        message=str(exc),
                        details={"min_version": min_version, "actual_version": effective_version},
                    )
                )
            else:
                if actual_tuple < min_tuple:
                    errors.append(
                        HygieneFinding(
                            code="version_below_minimum",
                            severity="error",
                            message=(
                                f"Active particlegan version {effective_version} is older than "
                                f"required minimum {min_version}."
                            ),
                            details={"min_version": min_version, "actual_version": effective_version},
                        )
                    )

    remediation = _build_remediation(
        errors=errors,
        warnings=warnings,
        expected_root=resolved_expected,
        import_root=import_root,
    )

    return InstallHygieneReport(
        python_executable=sys.executable,
        package_file=str(package_file) if package_file else None,
        package_dir=str(package_dir) if package_dir else None,
        import_root=str(import_root) if import_root else None,
        checkout_version=checkout_version,
        default_recipe=default_recipe,
        required_recipe=required_recipe,
        required_recipe_ok=required_recipe_ok,
        downstream_apis_ok=downstream_apis_ok,
        distributions=tuple(dist_list),
        editable_finders=tuple(finder_list),
        candidate_locations=tuple(candidate_list),
        pythonpath_particlegan_entries=tuple(pythonpath_hits),
        errors=tuple(errors),
        warnings=tuple(warnings),
        remediation=tuple(remediation),
    )


def assert_clean_install(
    *,
    expected_root: str | Path | None = None,
    required_recipe: str | None = "unified_v22",
    min_version: str | None = None,
    check_downstream_apis: bool = True,
    strict: bool = False,
) -> InstallHygieneReport:
    """Inspect active ParticleGAN installation and fail closed on hygiene errors."""
    report = inspect_particlegan_environment(
        expected_root=expected_root,
        required_recipe=required_recipe,
        min_version=min_version,
        check_downstream_apis=check_downstream_apis,
    )
    if not report.is_ok(strict=strict):
        raise InstallHygieneError(format_report(report, strict=strict), report)
    return report


def format_report(report: InstallHygieneReport, *, strict: bool = False) -> str:
    """Format an :class:`InstallHygieneReport` for human-readable terminal output."""
    status = "OK" if report.is_ok(strict=strict) else "FAIL"
    dist_summary = (
        ", ".join(
            f"{d.version} ({'editable -> ' + d.editable_root if d.editable and d.editable_root else 'non-editable'})"
            for d in report.distributions
        )
        if report.distributions
        else "none"
    )
    lines = [
        f"ParticleGAN install hygiene: {status}",
        f"  python:           {report.python_executable}",
        f"  particlegan file: {report.package_file or '<not imported>'}",
        f"  import root:      {report.import_root or '<unknown>'}",
        f"  checkout version: {report.checkout_version or '<non-checkout>'}",
        f"  distributions:    {dist_summary}",
        f"  default recipe:   {report.default_recipe or '<unknown>'}",
        f"  required recipe:  {report.required_recipe or '<none>'} ({'ok' if report.required_recipe_ok else 'FAIL'})",
        f"  downstream APIs:  {'ok' if report.downstream_apis_ok else 'FAIL'}",
    ]
    if report.errors:
        lines.append("Errors:")
        for finding in report.errors:
            lines.append(f"  - [{finding.code}] {finding.message}")
    if report.warnings:
        lines.append("Warnings:")
        for finding in report.warnings:
            lines.append(f"  - [{finding.code}] {finding.message}")
    if report.remediation:
        lines.append("Suggested remediation:")
        for step in report.remediation:
            lines.append(f"  {step}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``particlegan-doctor`` and ``python -m particlegan.install_hygiene``."""
    parser = argparse.ArgumentParser(
        prog="particlegan-doctor",
        description="Verify ParticleGAN editable install metadata, unified_v22 availability, and shadow-import hygiene.",
    )
    parser.add_argument(
        "--expected-root",
        type=Path,
        default=None,
        help="Require 'import particlegan' to resolve inside this checkout root directory.",
    )
    parser.add_argument(
        "--require-recipe",
        default="unified_v22",
        help="Recipe preset that must resolve cleanly (default: unified_v22; pass 'none' to skip).",
    )
    parser.add_argument(
        "--min-version",
        default=None,
        help="Minimum acceptable particlegan version (e.g. 0.20.1).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="Treat warnings (such as missing metadata or manual PYTHONPATH overrides) as failures.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit machine-readable JSON instead of human-readable text.",
    )
    args = parser.parse_args(argv)
    required_recipe = None if (args.require_recipe or "").lower() == "none" else args.require_recipe

    report = inspect_particlegan_environment(
        expected_root=args.expected_root,
        required_recipe=required_recipe,
        min_version=args.min_version,
    )
    if args.json:
        print(json.dumps(report.to_dict(strict=args.strict), indent=2, sort_keys=True))
    else:
        print(format_report(report, strict=args.strict))
    return 0 if report.is_ok(strict=args.strict) else 1


__all__ = [
    "CONSTRAINT_GEOMETRY_REQUIRED_SYMBOLS",
    "RECIPE_REQUIRED_METHODS",
    "TOP_LEVEL_REQUIRED_SYMBOLS",
    "UNIFIED_V22_REQUIRED_SYMBOLS",
    "CandidateLocation",
    "DistributionInfo",
    "EditableFinderInfo",
    "HygieneFinding",
    "InstallHygieneError",
    "InstallHygieneReport",
    "assert_clean_install",
    "format_report",
    "inspect_particlegan_environment",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
