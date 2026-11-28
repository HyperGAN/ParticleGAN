"""Exact retired Forge task/variant/view declarations for software-only unit tests.

These fixtures preserve the original UTF-8 bytes and Git blob identities of
declarations retired in the 2026-11-28 Forge cleanup so unit tests of legacy
infrastructure (behavior adapters, profile builders, dispositions, policy
clouds, historical view-history validation) keep exercising real contracts
without retaining dead task JSONs in ``configs/forge/``.

Nothing here is qualification input or a live Forge declaration.
"""
from __future__ import annotations

from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
from typing import Iterable

from experiments.forge.views import load_tasks

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/retired-forge-contracts-2026-11-28.json.gz"

_PACKET_CACHE: dict | None = None
_BYTES_CACHE: dict[str, bytes] = {}
_TASK_INDEX: dict[str, str] | None = None


def _packet() -> dict:
    global _PACKET_CACHE, _TASK_INDEX
    if _PACKET_CACHE is None:
        with gzip.open(FIXTURE, "rb") as stream:
            packet = json.loads(stream.read().decode("utf-8"))
        assert packet["schema"] == "forge_retired_software_test_fixtures_v1"
        assert packet["qualification_input"] is False
        _PACKET_CACHE = packet
        index: dict[str, str] = {}
        for rel, record in packet["files"].items():
            if rel.startswith(("configs/forge/tasks/", "configs/forge/task-variants/")):
                parsed = json.loads(record["text"])
                index[parsed["id"]] = rel
                index.setdefault(Path(rel).stem, rel)
        _TASK_INDEX = index
    return _PACKET_CACHE


def retired_files() -> dict[str, dict]:
    return _packet()["files"]


def retired_bytes(relative: str) -> bytes:
    cached = _BYTES_CACHE.get(relative)
    if cached is not None:
        return cached
    record = _packet()["files"][relative]
    data = record["text"].encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == record["sha256"]
    assert hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == record["git_blob"]
    _BYTES_CACHE[relative] = data
    return data


def retired_json(relative: str) -> dict:
    return json.loads(retired_bytes(relative).decode("utf-8"))


def load_retired_task(task_id: str) -> dict:
    """Return a deep copy of a retired task or task-variant declaration by id."""
    _packet()
    assert _TASK_INDEX is not None
    rel = _TASK_INDEX[task_id]
    return retired_json(rel)


def load_task_or_retired(task_id: str, root: Path = ROOT) -> dict:
    """Load a live task if present, otherwise its exact retired fixture."""
    live_path = Path(root) / "configs/forge/tasks" / f"{task_id}.json"
    if live_path.is_file():
        return json.loads(live_path.read_text(encoding="utf-8"))
    variant_path = Path(root) / "configs/forge/task-variants" / f"{task_id}.json"
    if variant_path.is_file():
        return json.loads(variant_path.read_text(encoding="utf-8"))
    return load_retired_task(task_id)


def load_retired_view(view_id: str) -> dict:
    """Return a deep copy of a retired view declaration by id."""
    return retired_json(f"configs/forge/views/{view_id}.json")


def load_view_or_retired(view_id: str, root: Path = ROOT) -> dict:
    live_path = Path(root) / "configs/forge/views" / f"{view_id}.json"
    if live_path.is_file():
        return json.loads(live_path.read_text(encoding="utf-8"))
    return load_retired_view(view_id)


def load_tasks_with_retired(root: Path = ROOT) -> dict[str, dict]:
    """Merge live tasks with retired task/variant fixtures (for archive replay only)."""
    merged: dict[str, dict] = {}
    for rel in sorted(retired_files()):
        if rel.startswith(("configs/forge/tasks/", "configs/forge/task-variants/")):
            card = retired_json(rel)
            merged[card["id"]] = card
    merged.update(load_tasks(root))
    return deepcopy(merged)


def restore_retired_configs(
    root: Path,
    *,
    tasks: bool = True,
    variants: bool = True,
    views: bool = False,
    only: Iterable[str] | None = None,
    overwrite: bool = False,
) -> Path:
    """Restore retired Forge JSON fixtures into a private test directory."""
    dest_root = Path(root).resolve()
    assert dest_root != ROOT.resolve(), "never restore retired fixtures into the live repository"
    wanted = set(only) if only is not None else None
    prefixes: list[str] = []
    if tasks:
        prefixes.append("configs/forge/tasks/")
    if variants:
        prefixes.append("configs/forge/task-variants/")
    if views:
        prefixes.append("configs/forge/views/")
    prefix_tuple = tuple(prefixes)
    for rel in sorted(retired_files()):
        if not rel.startswith(prefix_tuple):
            continue
        if wanted is not None and rel not in wanted and Path(rel).stem not in wanted:
            continue
        target = dest_root / rel
        assert target.resolve().is_relative_to(dest_root)
        if target.exists() and not overwrite:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(retired_bytes(rel))
    if variants:
        (dest_root / "configs/forge/task-variants").mkdir(parents=True, exist_ok=True)
    return dest_root
