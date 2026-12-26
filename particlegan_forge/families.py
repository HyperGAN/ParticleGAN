"""Decoupled per-family-module hashing and dynamic ``importlib`` dispatch helpers.

Keeps core adapter/suite source digests isolated from candidate family modules
(e.g., ``families.py``, ``families_round1.py``, ``families_round7.py``) so adding
new candidate rounds never edits the suite adapter and never stales prior receipts
from earlier rounds.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import importlib.util
from pathlib import Path
import re
from types import ModuleType
from typing import Any, Callable, Mapping, Sequence

from .contracts import file_hash

_FAMILY_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\.py$")


def validate_family_module_name(name: str) -> str:
    """Validate that ``name`` is a simple ``<module>.py`` filename with no path segments."""
    if not isinstance(name, str):
        raise ValueError(f"family_module must be a string filename, got {type(name).__name__}")
    cleaned = name.strip()
    if not _FAMILY_MODULE_RE.fullmatch(cleaned):
        raise ValueError(
            f"invalid family_module {name!r}; expected simple Python module filename '<name>.py'"
        )
    return cleaned


def _validate_relative_source(package_dir: Path, rel_name: str) -> Path:
    if not isinstance(rel_name, str) or not rel_name.strip():
        raise ValueError(f"invalid adapter source filename: {rel_name!r}")
    rel = Path(rel_name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"adapter source filename must be relative within package_dir: {rel_name!r}")
    base = package_dir.resolve()
    candidate_path = (base / rel).resolve()
    try:
        candidate_path.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"adapter source path escapes package_dir: {rel_name!r}") from exc
    return candidate_path


def adapter_files_digest(
    package_dir: Path | str,
    files: Sequence[str],
    *,
    strict: bool = False,
) -> dict[str, str]:
    """Return ``{filename: sha256}`` strictly for declared core adapter files (never family modules)."""
    if not files:
        raise ValueError("files must be a nonempty sequence of core adapter filenames")
    base = Path(package_dir)
    out: dict[str, str] = {}
    for name in files:
        path = _validate_relative_source(base, name)
        if path.is_file():
            out[name] = file_hash(path)
        elif strict:
            raise FileNotFoundError(f"missing core adapter source file: {path}")
        else:
            out[name] = "absent"
    return out


def _candidate_overrides(candidate: Any) -> Mapping[str, Any]:
    overrides = getattr(candidate, "recipe_overrides", None)
    if overrides is None and isinstance(candidate, Mapping):
        overrides = candidate.get("recipe_overrides", {})
    if overrides is None:
        return {}
    if not isinstance(overrides, Mapping):
        raise ValueError("candidate recipe_overrides must be a mapping")
    return overrides


def resolve_family_module_name(
    candidate: Any,
    *,
    default: str | None = None,
    family_map: Mapping[str, str] | None = None,
    key: str = "family_module",
    family_key: str = "family",
) -> str | None:
    """Resolve the active ``<module>.py`` filename for ``candidate`` without importing it."""
    overrides = _candidate_overrides(candidate)
    if key in overrides and overrides[key] is not None:
        raw = overrides[key]
        if not isinstance(raw, str):
            raise ValueError(f"candidate {key!r} must be a string filename, got {type(raw).__name__}")
        if raw.strip():
            return validate_family_module_name(raw)
    if family_map and family_key in overrides and overrides[family_key] is not None:
        family = str(overrides[family_key]).strip()
        if family in family_map:
            return validate_family_module_name(family_map[family])
    if default is not None:
        return validate_family_module_name(default)
    return None


def resolve_package_dir(package: str) -> Path:
    """Locate the filesystem directory for ``package`` without importing submodules."""
    if not isinstance(package, str) or not package.strip():
        raise ValueError(f"package must be a nonempty dotted module name, got {package!r}")
    spec = importlib.util.find_spec(package)
    if spec is None:
        importlib.invalidate_caches()
        spec = importlib.util.find_spec(package)
    if spec is None:
        raise ModuleNotFoundError(f"cannot locate package {package!r}", name=package)
    if spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            p = Path(loc)
            if p.is_dir():
                return p.resolve()
    if spec.origin:
        return Path(spec.origin).resolve().parent
    raise ValueError(f"package {package!r} has no filesystem directory")


def candidate_implementation(
    candidate: Any,
    package_dir: Path | str,
    *,
    default: str | None = None,
    family_map: Mapping[str, str] | None = None,
    resolver: Callable[[Any], str | None] | None = None,
    key: str = "family_module",
    family_key: str = "family",
    strict: bool = True,
) -> dict[str, str]:
    """Return ``{family_module: sha256}`` strictly for ``candidate``'s active family module."""
    if resolver is not None:
        raw_name = resolver(candidate)
        mod_name = validate_family_module_name(raw_name) if raw_name is not None else None
    else:
        mod_name = resolve_family_module_name(
            candidate,
            default=default,
            family_map=family_map,
            key=key,
            family_key=family_key,
        )
    if mod_name is None:
        raise ValueError(
            "candidate does not declare a family_module and no default/family_map matched"
        )
    path = Path(package_dir) / mod_name
    if path.is_file():
        return {mod_name: file_hash(path)}
    if strict:
        raise FileNotFoundError(f"missing candidate family module: {path}")
    return {mod_name: "absent"}


def import_family_module(
    candidate: Any,
    *,
    package: str,
    default: str | None = None,
    family_map: Mapping[str, str] | None = None,
    resolver: Callable[[Any], str | None] | None = None,
    key: str = "family_module",
    family_key: str = "family",
) -> ModuleType:
    """Dynamically import ``candidate``'s active family module via ``importlib``.

    Invalidates import caches on a target-module miss so newly created round
    modules (e.g., ``families_round7.py``) load immediately inside long-lived
    processes without editing or reloading the suite adapter.
    """
    if not isinstance(package, str) or not package.strip():
        raise ValueError(f"package must be a nonempty dotted module name, got {package!r}")
    if resolver is not None:
        raw_name = resolver(candidate)
        mod_name = validate_family_module_name(raw_name) if raw_name is not None else None
    else:
        mod_name = resolve_family_module_name(
            candidate,
            default=default,
            family_map=family_map,
            key=key,
            family_key=family_key,
        )
    if mod_name is None:
        raise ValueError(
            "candidate does not declare a family_module and no default/family_map matched"
        )
    mod_stem = mod_name[:-3]
    full_name = f"{package}.{mod_stem}"
    try:
        return importlib.import_module(f".{mod_stem}", package)
    except ModuleNotFoundError as exc:
        if exc.name in {full_name, mod_stem, package}:
            importlib.invalidate_caches()
            return importlib.import_module(f".{mod_stem}", package)
        raise


def dispatch_family_entrypoint(
    candidate: Any,
    *,
    package: str,
    entrypoint: str = "train_family_task",
    default: str | None = None,
    family_map: Mapping[str, str] | None = None,
    resolver: Callable[[Any], str | None] | None = None,
    key: str = "family_module",
    family_key: str = "family",
) -> Callable:
    """Dynamically import ``candidate``'s family module and return its callable entrypoint."""
    module = import_family_module(
        candidate,
        package=package,
        default=default,
        family_map=family_map,
        resolver=resolver,
        key=key,
        family_key=family_key,
    )
    fn = getattr(module, entrypoint, None)
    if not callable(fn):
        raise AttributeError(
            f"family module {module.__name__!r} does not define callable entrypoint {entrypoint!r}"
        )
    return fn


@dataclass(frozen=True)
class FamilyModuleConfig:
    """Opt-in per-family-module hashing & decoupled adapter source configuration."""

    family_dir: Path | None = None
    family_package: str | None = None
    source_files: tuple[str, ...] | None = None
    source_dir: Path | None = None
    default_family_module: str | None = None
    family_map: dict[str, str] | None = None
    family_resolver: Callable[[Any], str | None] | None = None
    require_family_module: bool = False

    def __post_init__(self) -> None:
        if self.default_family_module is not None:
            validate_family_module_name(self.default_family_module)
        if self.family_map is not None:
            for mod_name in self.family_map.values():
                validate_family_module_name(mod_name)
        if self.source_files is not None:
            if not self.source_files:
                raise ValueError("source_files must be nonempty when specified")
            source_set = {Path(f).name for f in self.source_files}
            overlap: list[str] = []
            if self.default_family_module and self.default_family_module in source_set:
                overlap.append(self.default_family_module)
            if self.family_map:
                overlap.extend(m for m in self.family_map.values() if m in source_set)
            if overlap:
                raise ValueError(
                    "source_files must stay decoupled from family modules: "
                    + ", ".join(sorted(set(overlap)))
                )

    @property
    def has_family_hashing(self) -> bool:
        return self.family_dir is not None or self.family_package is not None

    def resolved_family_dir(self) -> Path | None:
        if self.family_dir is not None:
            return Path(self.family_dir).resolve()
        if self.family_package is not None:
            return resolve_package_dir(self.family_package)
        return None

    def resolve_candidate_implementation(
        self,
        candidate: Any,
        *,
        strict: bool = True,
    ) -> dict[str, str] | None:
        """Compute ``{family_module: sha256}`` for ``candidate`` if family hashing is configured."""
        fdir = self.resolved_family_dir()
        if fdir is None:
            return None
        if self.family_resolver is not None:
            raw_name = self.family_resolver(candidate)
            mod_name = validate_family_module_name(raw_name) if raw_name is not None else None
        else:
            mod_name = resolve_family_module_name(
                candidate,
                default=self.default_family_module,
                family_map=self.family_map,
            )
        if mod_name is None:
            if self.require_family_module:
                raise ValueError(
                    f"candidate {getattr(candidate, 'id', candidate)!r} must declare family_module"
                )
            return None
        if self.source_files is not None and mod_name in {Path(f).name for f in self.source_files}:
            raise ValueError(
                f"family_module {mod_name!r} overlaps core adapter source_files {list(self.source_files)!r}"
            )
        path = fdir / mod_name
        if path.is_file():
            return {mod_name: file_hash(path)}
        if strict:
            raise FileNotFoundError(f"missing candidate family module: {path}")
        return {mod_name: "absent"}
