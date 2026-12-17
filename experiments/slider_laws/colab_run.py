#!/usr/bin/env python3
"""Parallel, crash-proof 2-GPU Google Colab runner for PR #748 slider Law experiments.

Orchestrates ``experiments/slider_laws/run.py`` across up to 2 matched Google Colab
GPU VMs while strictly preserving hardware/precision cohort discipline and leaving
local GPUs untouched:

- **Zero local GPU usage:** Every local subprocess runs with
  ``CUDA_VISIBLE_DEVICES=""``; all CUDA compute runs exclusively on Colab VMs.
- **Matched GPU cohort policy (no silent cohort mixing):**
  Under ``--gpu auto``, tries matched 2-GPU native-BF16 cohorts first
  (``2x L4`` -> ``2x A100`` -> ``2x H100`` -> ``2x G4``), gracefully keeps a live
  ``1x <tier>`` BF16 GPU if the 2nd slot fails (unless ``--strict-two-gpus``), and
  falls back to an explicitly tagged ``1x T4`` FP32 cohort only if all BF16 tiers
  fail (unless ``--require-bf16``). Passing an explicit ``--gpu L4|A100|H100|G4|T4``
  strictly pins that tier with zero cross-tier fallback for matched A/B comparisons.
  Every worker verifies ``nvidia-smi`` + native BF16 support at bootstrap and aborts
  if any worker's hardware/precision cohort mismatches.
- **Two-layer VM teardown:** Local ``ActiveSessionRegistry`` + ``atexit`` +
  ``SIGINT``/``SIGTERM`` handlers + ``try/finally`` stop every VM immediately;
  VM-side detached ``watchdog.py`` self-unassigns via ``TBE_RUNTIME_ADDR`` if the
  local host disconnects, stalls, or hits ``--max-minutes``.
- **Colab CLI hardening:** Uses isolated per-worker ``--config`` files, hard
  OS-level process-group timeouts (``SIGTERM`` -> ``SIGKILL``), ``stdin=DEVNULL``
  on every ``colab ssh`` call (preventing ``tcsetattr: Input/output error`` hangs),
  and bounded transport retries on ``rc=124``.
- **Gitignored, easy-to-tail logs:** All configs, logs, downloaded result tarballs,
  and summaries live under ``<worktree>/runs/colab-pr748/<run-id>/``.
"""
from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import queue as stdlib_queue
import shlex
import signal
import subprocess
import sys
import tarfile
import textwrap
import threading
import time
from typing import Any

WORKTREE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))

from ops.colab_forge import (  # noqa: E402
    COLAB_GPU_SPECS,
    DEFAULT_REPO_URL,
    WATCHDOG_ARM_PY,
    ActiveSessionRegistry,
    _parse_colab_sessions_output,
    run_id_stamp,
    run_with_hard_timeout,
    utc_stamp,
)

BF16_GPU_TIERS: tuple[str, ...] = ("L4", "A100", "H100", "G4")
FP32_FALLBACK_TIERS: tuple[str, ...] = ("T4",)
ALL_GPU_TIERS: tuple[str, ...] = (*BF16_GPU_TIERS, *FP32_FALLBACK_TIERS)
# Heaviest-first default ordering for balanced 2-GPU dynamic queue draining.
DEFAULT_EXPERIMENT_ORDER: tuple[str, ...] = ("2", "3", "6", "4", "5", "1", "7")
TRANSIENT_TRANSPORT_RETRY_RCS = frozenset({124})
OVERLAY_ALLOWED_PREFIXES: tuple[str, ...] = (
    "particlegan/",
    "experiments/",
    "benchmarks/",
    "lib/",
    "configs/",
    "pyproject.toml",
)

_SESSION_REGISTRY = ActiveSessionRegistry()
atexit.register(_SESSION_REGISTRY.stop_all)


def _local_cpu_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return a subprocess environment that keeps local GPUs strictly untouched."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    if extra:
        env.update(extra)
    return env


def normalize_gpu_choice(raw: str) -> str:
    token = raw.strip()
    if token.lower() == "auto":
        return "auto"
    upper = token.upper()
    if upper not in ALL_GPU_TIERS:
        allowed = ", ".join(("auto", *ALL_GPU_TIERS))
        raise ValueError(f"Unsupported --gpu {raw!r}; choose from: {allowed}")
    return upper


def parse_experiments_arg(raw: str) -> list[str]:
    items = [tok.strip().lower().removeprefix("exp") for tok in raw.split(",") if tok.strip()]
    if not items:
        raise ValueError("--experiments must specify at least one experiment id")
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def parse_shards_arg(raw: str | None) -> list[list[str]] | None:
    if raw is None or not raw.strip():
        return None
    shards: list[list[str]] = []
    for group in raw.split(";"):
        items = [tok.strip().lower().removeprefix("exp") for tok in group.split(",") if tok.strip()]
        if items:
            shards.append(items)
    if not shards:
        raise ValueError("--shards must contain at least one non-empty comma-separated group")
    return shards


@dataclass(frozen=True)
class AllocationAttempt:
    gpu_tier: str
    target_workers: int
    expect_bf16: bool
    cohort_tag: str


def build_allocation_ladder(
    gpu_mode: str,
    *,
    workers: int = 2,
    require_bf16: bool = False,
    strict_two_gpus: bool = False,
) -> list[AllocationAttempt]:
    """Build the ordered matched-cohort allocation ladder.

    Never mixes different GPU tiers across workers of the same run.
    """
    mode = normalize_gpu_choice(gpu_mode)
    req_workers = max(1, int(workers))

    if mode != "auto":
        expect_bf16 = mode in BF16_GPU_TIERS
        if require_bf16 and not expect_bf16:
            raise ValueError(f"--gpu {mode} cannot satisfy --require-bf16 (SM 7.5 T4 is FP32 only)")
        tag = f"bf16_{mode.lower()}" if expect_bf16 else f"fp32_{mode.lower()}"
        effective_workers = 1 if (mode == "T4" and req_workers > 1 and not strict_two_gpus) else req_workers
        return [AllocationAttempt(mode, effective_workers, expect_bf16, tag)]

    ladder: list[AllocationAttempt] = []
    if req_workers >= 2:
        for tier in BF16_GPU_TIERS:
            ladder.append(AllocationAttempt(tier, req_workers, True, f"bf16_{tier.lower()}"))
    if not strict_two_gpus or req_workers == 1:
        for tier in BF16_GPU_TIERS:
            if not any(a.gpu_tier == tier and a.target_workers == 1 for a in ladder):
                ladder.append(AllocationAttempt(tier, 1, True, f"bf16_{tier.lower()}"))
    if not require_bf16:
        for tier in FP32_FALLBACK_TIERS:
            ladder.append(AllocationAttempt(tier, 1, False, f"fp32_{tier.lower()}"))
    return ladder


def _effective_boot_timeout(boot_timeout: int, assign_retries: int, retry_backoff: float) -> int:
    """Ensure hard timeout does not prematurely kill colab new mid-retry."""
    min_needed = int((max(0, assign_retries) + 1) * (35.0 + max(0.0, retry_backoff)) + 30.0)
    return max(int(boot_timeout), min_needed)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def prepare_worktree_payload(root: Path, run_dir: Path, *, write_files: bool = True) -> dict[str, Any]:
    """Pack unpushed commits + dirty/untracked worktree overlay for Colab VMs.

    Works identically in a main checkout or a ``git worktree`` and never mutates
    the repository working tree.
    """
    env = _local_cpu_env()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, env=env, text=True).strip()
    branch = subprocess.check_output(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root, env=env, text=True
    ).strip()
    pushed_proc = subprocess.run(
        ["git", "branch", "-r", "--contains", head],
        cwd=root,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    pushed = pushed_proc.returncode == 0 and bool(pushed_proc.stdout.strip())

    status_out = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        env=env,
        text=True,
    )
    dirty_files: list[str] = []
    deleted_files: list[str] = []
    for line in status_out.splitlines():
        if len(line) < 4:
            continue
        code = line[:2]
        rel = line[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1]
        if "__pycache__/" in rel or rel.endswith(".pyc"):
            continue
        if not any(rel == p or rel.startswith(p) for p in OVERLAY_ALLOWED_PREFIXES):
            continue
        full = root / rel
        if "D" in code and not full.exists():
            deleted_files.append(rel)
        elif full.is_file():
            dirty_files.append(rel)

    dirty_files = sorted(set(dirty_files))
    deleted_files = sorted(set(deleted_files))

    bundle_path: Path | None = None
    overlay_path: Path | None = None
    overlay_sha256: str | None = None

    if write_files:
        run_dir.mkdir(parents=True, exist_ok=True)
        if not pushed:
            bundle_path = run_dir / "branch.bundle"
            base_proc = subprocess.run(
                ["git", "merge-base", "origin/develop", "HEAD"],
                cwd=root,
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )
            if base_proc.returncode == 0 and base_proc.stdout.strip():
                rev_args = ["^origin/develop", "HEAD"]
            else:
                rev_args = ["HEAD"]
            subprocess.run(
                ["git", "bundle", "create", str(bundle_path), *rev_args],
                cwd=root,
                env=env,
                check=True,
                capture_output=True,
            )
        if dirty_files or deleted_files:
            overlay_path = run_dir / "worktree-overlay.tar.gz"
            with tarfile.open(overlay_path, "w:gz") as tf:
                for rel in dirty_files:
                    tf.add(root / rel, arcname=rel)
            overlay_sha256 = _sha256_file(overlay_path)

    return {
        "worktree_root": str(root),
        "branch": branch,
        "sha": head,
        "pushed": pushed,
        "bundle_path": str(bundle_path) if bundle_path else None,
        "overlay_path": str(overlay_path) if overlay_path else None,
        "overlay_sha256": overlay_sha256,
        "dirty_files": dirty_files,
        "deleted_files": deleted_files,
        "dirty_file_count": len(dirty_files),
    }


VM_PROVENANCE_PY = textwrap.dedent(
    """
    import json, os, platform, subprocess, sys, torch
    smi = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip().splitlines()[0]
    parts = [p.strip() for p in smi.split(",")]
    bf16_native = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False))
    rec = {
        "gpu_name": parts[0] if len(parts) > 0 else "",
        "memory_total": parts[1] if len(parts) > 1 else "",
        "memory_free": parts[2] if len(parts) > 2 else "",
        "driver_version": parts[3] if len(parts) > 3 else "",
        "compute_cap": parts[4] if len(parts) > 4 else "",
        "bf16_native": bf16_native,
        "precision_cohort": "bf16_channels_last" if bf16_native else "fp32",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "nproc": os.cpu_count(),
        "hostname": platform.node(),
    }
    with open("/content/vm_provenance.json", "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, sort_keys=True)
    print("VM_PROVENANCE_JSON=" + json.dumps(rec, sort_keys=True))
    """
).strip()


def parse_vm_provenance(output: str) -> dict[str, Any]:
    for line in reversed(output.splitlines()):
        marker = "VM_PROVENANCE_JSON="
        idx = line.find(marker)
        if idx != -1:
            return json.loads(line[idx + len(marker) :].strip())
    raise RuntimeError("Failed to parse VM_PROVENANCE_JSON from Colab bootstrap output")


def assert_cohort_homogeneity(
    provenances: list[dict[str, Any]],
    *,
    expected_tier: str,
    expect_bf16: bool,
) -> dict[str, Any]:
    """Verify every allocated worker belongs to the exact same GPU & precision cohort."""
    if not provenances:
        raise RuntimeError("No worker provenances available for cohort check")
    spec = COLAB_GPU_SPECS[expected_tier]
    expected_model = str(spec["cuda_model"] or "")
    cohort_keys: set[tuple[str, str, bool]] = set()
    for p in provenances:
        gpu_name = str(p.get("gpu_name", ""))
        compute_cap = str(p.get("compute_cap", ""))
        bf16_native = bool(p.get("bf16_native", False))
        if expected_model and expected_tier.upper() not in gpu_name.upper():
            raise RuntimeError(
                f"Cohort mismatch: expected tier {expected_tier} ({expected_model}), got {gpu_name!r}"
            )
        if bf16_native != expect_bf16:
            raise RuntimeError(
                f"Precision cohort mismatch on {gpu_name}: expected bf16_native={expect_bf16}, "
                f"got bf16_native={bf16_native} (SM {compute_cap})"
            )
        cohort_keys.add((gpu_name, compute_cap, bf16_native))
    if len(cohort_keys) != 1:
        raise RuntimeError(f"Heterogeneous worker pool rejected to protect cohort purity: {sorted(cohort_keys)}")
    gpu_name, compute_cap, bf16_native = next(iter(cohort_keys))
    return {
        "gpu_tier": expected_tier,
        "gpu_name": gpu_name,
        "compute_cap": compute_cap,
        "bf16_native": bf16_native,
        "precision_cohort": "bf16_channels_last" if bf16_native else "fp32",
        "workers": provenances,
    }


@dataclass
class SliderColabWorker:
    """One isolated warm Google Colab VM worker for ``experiments/slider_laws/run.py``."""

    slot_index: int
    worker_name: str
    gpu_tier: str
    run_dir: Path
    repo_url: str
    payload: dict[str, Any]
    assign_retries: int = 3
    retry_backoff: float = 15.0
    boot_timeout: int = 210
    max_minutes: int = 90
    idle_grace_minutes: int = 10
    stall_minutes: int = 25
    exp_timeout_seconds: int = 1800
    transport_retries: int = 1
    transport_retry_backoff: float = 3.0
    alive: bool = False
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cfg = self.run_dir / f"gpu{self.slot_index}.colab.json"
        self.log = self.run_dir / f"gpu{self.slot_index}.log"

    def _log(self, msg: str) -> None:
        line = f"[{utc_stamp()}] [gpu{self.slot_index}:{self.worker_name}] {msg}\n"
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a", encoding="utf-8") as f:
            f.write(line)
        print(line, end="", flush=True)

    def _colab(
        self,
        args: list[str],
        *,
        timeout: float,
        stdin_text: str | None = None,
        capture: bool = False,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[int, str]:
        return run_with_hard_timeout(
            ["colab", "--config", str(self.cfg), *args],
            timeout_seconds=timeout,
            stdin_text=stdin_text,
            env=_local_cpu_env(extra_env),
            log_file=self.log,
            capture=capture,
        )

    def _colab_retry(
        self,
        args: list[str],
        *,
        timeout: float,
        label: str,
        stdin_text: str | None = None,
        capture: bool = False,
    ) -> tuple[int, str]:
        attempts = 1 + max(0, int(self.transport_retries))
        rc, out = 0, ""
        for attempt in range(1, attempts + 1):
            rc, out = self._colab(args, timeout=timeout, stdin_text=stdin_text, capture=capture)
            if rc == 0 or rc not in TRANSIENT_TRANSPORT_RETRY_RCS or attempt >= attempts:
                return rc, out
            self._log(
                f"{label} transient timeout (rc={rc}) attempt {attempt}/{attempts}; "
                f"retrying in {self.transport_retry_backoff:.1f}s..."
            )
            time.sleep(self.transport_retry_backoff)
        return rc, out

    def allocate(self) -> tuple[bool, str]:
        """Try to allocate this Colab GPU VM; returns ``(ok, reason)``."""
        spec = COLAB_GPU_SPECS[self.gpu_tier]
        cmd = ["new", "-s", self.worker_name, "--gpu", str(spec["colab_flag"])]
        eff_timeout = _effective_boot_timeout(self.boot_timeout, self.assign_retries, self.retry_backoff)
        self._log(
            f"Provisioning Colab {self.gpu_tier} (retries={self.assign_retries}, "
            f"backoff={self.retry_backoff}s, timeout={eff_timeout}s)..."
        )
        rc, out = self._colab(
            cmd,
            timeout=eff_timeout,
            capture=True,
            extra_env={
                "COLAB_CLI_ASSIGN_RETRIES": str(self.assign_retries),
                "COLAB_CLI_RETRY_BACKOFF": str(self.retry_backoff),
            },
        )
        if rc != 0:
            last_line = next((ln.strip() for ln in reversed(out.splitlines()) if ln.strip()), f"rc={rc}")
            self._log(f"Allocation failed for {self.gpu_tier} (rc={rc}): {last_line}")
            return False, f"rc={rc}: {last_line}"
        self.alive = True
        _SESSION_REGISTRY.register(self.worker_name, self.cfg)
        time.sleep(4)
        return True, "ready"

    def arm_watchdog_and_bootstrap(self) -> dict[str, Any]:
        """Arm VM watchdog, sync worktree code, install editable pkg, and capture provenance."""
        armed = False
        for attempt in range(1, 4):
            rc, _ = self._colab(
                [
                    "exec",
                    "-s",
                    self.worker_name,
                    "--timeout",
                    "30",
                    "--env",
                    f"CF_MAX_SECONDS={self.max_minutes * 60}",
                    "--env",
                    f"CF_IDLE_GRACE_SECONDS={self.idle_grace_minutes * 60}",
                    "--env",
                    f"CF_STALL_SECONDS={self.stall_minutes * 60}",
                ],
                timeout=45,
                stdin_text=WATCHDOG_ARM_PY,
            )
            if rc == 0:
                armed = True
                break
            self._log(f"Watchdog arm attempt {attempt}/3 failed (rc={rc}); retrying in 5s...")
            time.sleep(5)
        if not armed:
            self.stop()
            raise RuntimeError(f"Watchdog arm failed on {self.worker_name}; VM stopped for safety.")

        if self.payload.get("bundle_path"):
            self._log("Uploading unpushed branch git bundle...")
            rc, _ = self._colab_retry(
                ["upload", "-s", self.worker_name, str(self.payload["bundle_path"]), "/content/branch.bundle"],
                timeout=120,
                label="Branch bundle upload",
            )
            if rc != 0:
                raise RuntimeError(f"Branch bundle upload failed on {self.worker_name} (rc={rc})")

        if self.payload.get("overlay_path"):
            self._log(f"Uploading worktree overlay ({self.payload['dirty_file_count']} file(s))...")
            rc, _ = self._colab_retry(
                [
                    "upload",
                    "-s",
                    self.worker_name,
                    str(self.payload["overlay_path"]),
                    "/content/worktree-overlay.tar.gz",
                ],
                timeout=120,
                label="Worktree overlay upload",
            )
            if rc != 0:
                raise RuntimeError(f"Overlay upload failed on {self.worker_name} (rc={rc})")

        sha = str(self.payload["sha"])
        deleted_cmds = "\n".join(
            f"rm -f {shlex.quote(rel)}" for rel in self.payload.get("deleted_files", [])
        )
        prov_b64_cmd = shlex.quote(VM_PROVENANCE_PY)
        bootstrap_sh = textwrap.dedent(
            f"""
            set -euo pipefail
            exec > >(tee -a /content/forge_job.log) 2>&1
            rm -rf /content/ParticleGAN
            git clone --depth 10 --branch develop {shlex.quote(self.repo_url)} /content/ParticleGAN
            cd /content/ParticleGAN
            ACTUAL=$(git rev-parse HEAD)
            if [ "$ACTUAL" != {shlex.quote(sha)} ]; then
              if [ -f /content/branch.bundle ]; then
                git fetch /content/branch.bundle HEAD:refs/heads/colab-branch || (git fetch --unshallow origin develop && git fetch /content/branch.bundle HEAD:refs/heads/colab-branch)
                git checkout {shlex.quote(sha)}
              else
                git fetch --depth 1 origin {shlex.quote(sha)}
                git checkout {shlex.quote(sha)}
              fi
            fi
            if [ -f /content/worktree-overlay.tar.gz ]; then
              tar -xzf /content/worktree-overlay.tar.gz -C /content/ParticleGAN
            fi
            {deleted_cmds}
            uv pip install --system --no-build-isolation --no-deps -e .
            python3 -c "import scipy" 2>/dev/null || uv pip install --system 'scipy>=1.10,<2'
            python3 -c "import ot" 2>/dev/null || uv pip install --system 'POT>=0.9.5,<0.10'
            python3 -c {prov_b64_cmd}
            touch /content/forge_heartbeat
            echo "[vm] Bootstrap complete at $(git rev-parse --short HEAD)"
            """
        ).strip()
        self._log(f"Bootstrapping ParticleGAN at {sha[:12]} via uv...")
        rc, out = self._colab(
            ["ssh", "-s", self.worker_name, "--", "bash", "-lc", bootstrap_sh],
            timeout=300,
            capture=True,
        )
        if rc != 0:
            raise RuntimeError(f"Bootstrap failed on {self.worker_name} (rc={rc})")
        prov = parse_vm_provenance(out)
        prov["worker_name"] = self.worker_name
        prov["slot_index"] = self.slot_index
        prov["git_sha"] = sha
        self.provenance = prov
        self._log(
            f"Warm VM ready: {prov['gpu_name']} (SM {prov['compute_cap']}, "
            f"bf16_native={prov['bf16_native']}, torch={prov['torch']}, cuda={prov['cuda']})"
        )
        return prov

    def run_experiment(
        self,
        exp_id: str,
        *,
        smoke: bool = False,
        recipe: str = "unified_v20",
        seed: int = 0,
        arms: str | None = None,
        extra_args: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run one isolated experiment id on this VM and immediately download its outputs."""
        remote_dir = f"/content/slider_out/exp_{exp_id}"
        remote_tar = f"/content/slider_exp_{exp_id}.tar.gz"
        local_tar = self.run_dir / f"exp_{exp_id}.tar.gz"
        local_out_dir = self.run_dir / "results" / f"exp_{exp_id}"

        cmd_parts = [
            "python3",
            "-u",
            "-m",
            "experiments.slider_laws.run",
            "--experiments",
            str(exp_id),
            "--device",
            "cuda",
            "--recipe",
            str(recipe),
            "--seed",
            str(int(seed)),
            "--out-dir",
            remote_dir,
        ]
        if arms:
            cmd_parts.extend(["--arms", str(arms)])
        if smoke:
            cmd_parts.append("--smoke")
        if extra_args:
            cmd_parts.extend(extra_args)
        cmd_str = " ".join(shlex.quote(tok) for tok in cmd_parts)

        run_sh = textwrap.dedent(
            f"""
            set -euo pipefail
            rm -f /content/forge_job.done
            touch /content/forge_heartbeat
            exec > >(tee -a /content/forge_job.log) 2>&1
            cd /content/ParticleGAN
            rm -rf {shlex.quote(remote_dir)} {shlex.quote(remote_tar)}
            mkdir -p {shlex.quote(remote_dir)}
            echo "[vm] === START exp={exp_id} cmd: {cmd_str} ==="
            set +e
            PYTHONUNBUFFERED=1 {cmd_str}
            EXP_RC=$?
            set -e
            cp -f /content/vm_provenance.json {shlex.quote(remote_dir)}/vm_provenance.json 2>/dev/null || true
            tar -czf {shlex.quote(remote_tar)} -C {shlex.quote(remote_dir)} .
            touch /content/forge_heartbeat
            echo "[vm] === END exp={exp_id} rc=$EXP_RC ==="
            exit $EXP_RC
            """
        ).strip()

        self._log(f"Running exp={exp_id} (smoke={smoke})...")
        t0 = time.monotonic()
        rc, _ = self._colab(
            ["ssh", "-s", self.worker_name, "--", "bash", "-lc", run_sh],
            timeout=self.exp_timeout_seconds,
        )
        elapsed = round(time.monotonic() - t0, 2)

        dl_rc, _ = self._colab_retry(
            ["download", "-s", self.worker_name, remote_tar, str(local_tar)],
            timeout=180,
            label=f"Download exp_{exp_id}",
        )
        extracted_files: list[str] = []
        if dl_rc == 0 and local_tar.is_file():
            local_out_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(local_tar, "r:gz") as tf:
                tf.extractall(local_out_dir, filter="data")
            extracted_files = sorted(
                str(p.relative_to(local_out_dir)) for p in local_out_dir.rglob("*") if p.is_file()
            )
        self._log(
            f"Finished exp={exp_id} in {elapsed:.1f}s (run_rc={rc}, dl_rc={dl_rc}, files={len(extracted_files)})"
        )
        return {
            "exp_id": str(exp_id),
            "worker_name": self.worker_name,
            "slot_index": self.slot_index,
            "gpu_tier": self.gpu_tier,
            "gpu_name": self.provenance.get("gpu_name"),
            "precision_cohort": self.provenance.get("precision_cohort"),
            "run_rc": rc,
            "download_rc": dl_rc,
            "elapsed_seconds": elapsed,
            "local_dir": str(local_out_dir),
            "extracted_files": extracted_files,
        }

    def mark_done_and_stop(self) -> None:
        if not self.alive:
            return
        self.stop()

    def stop(self) -> None:
        if not self.alive:
            return
        self.alive = False
        _SESSION_REGISTRY.unregister(self.worker_name)
        self._log(f"Stopping Colab VM {self.worker_name}...")
        self._colab_retry(
            ["stop", "-s", self.worker_name],
            timeout=30,
            label=f"Stop {self.worker_name}",
        )
        self._log("Session released.")


def provision_matched_pool(
    *,
    run_dir: Path,
    run_tag: str,
    repo_url: str,
    payload: dict[str, Any],
    gpu_mode: str,
    workers: int,
    require_bf16: bool,
    strict_two_gpus: bool,
    assign_retries: int,
    retry_backoff: float,
    stagger_seconds: float,
    boot_timeout: int,
    max_minutes: int,
    idle_grace_minutes: int,
    stall_minutes: int,
    exp_timeout_seconds: int,
) -> tuple[list[SliderColabWorker], dict[str, Any]]:
    """Allocate a strictly homogeneous pool of 1 or 2 Colab GPUs following the cohort ladder."""
    ladder = build_allocation_ladder(
        gpu_mode,
        workers=workers,
        require_bf16=require_bf16,
        strict_two_gpus=strict_two_gpus,
    )
    tried_failures: list[str] = []
    seen_tiers: set[str] = set()

    for step in ladder:
        if step.gpu_tier in seen_tiers and step.target_workers == 1:
            # Tier already attempted at target_workers >= 2 and failed slot 1.
            continue
        seen_tiers.add(step.gpu_tier)

        w1 = SliderColabWorker(
            slot_index=1,
            worker_name=f"sl-{run_tag}-{step.gpu_tier.lower()}-g1",
            gpu_tier=step.gpu_tier,
            run_dir=run_dir,
            repo_url=repo_url,
            payload=payload,
            assign_retries=assign_retries,
            retry_backoff=retry_backoff,
            boot_timeout=boot_timeout,
            max_minutes=max_minutes,
            idle_grace_minutes=idle_grace_minutes,
            stall_minutes=stall_minutes,
            exp_timeout_seconds=exp_timeout_seconds,
        )
        ok1, reason1 = w1.allocate()
        if not ok1:
            tried_failures.append(f"{step.gpu_tier}#1: {reason1}")
            continue

        pool = [w1]
        if step.target_workers >= 2:
            if stagger_seconds > 0:
                time.sleep(stagger_seconds)
            w2 = SliderColabWorker(
                slot_index=2,
                worker_name=f"sl-{run_tag}-{step.gpu_tier.lower()}-g2",
                gpu_tier=step.gpu_tier,
                run_dir=run_dir,
                repo_url=repo_url,
                payload=payload,
                assign_retries=assign_retries,
                retry_backoff=retry_backoff,
                boot_timeout=boot_timeout,
                max_minutes=max_minutes,
                idle_grace_minutes=idle_grace_minutes,
                stall_minutes=stall_minutes,
                exp_timeout_seconds=exp_timeout_seconds,
            )
            ok2, reason2 = w2.allocate()
            if ok2:
                pool.append(w2)
            else:
                tried_failures.append(f"{step.gpu_tier}#2: {reason2}")
                if strict_two_gpus:
                    print(
                        f"[colab_run] --strict-two-gpus set and 2nd {step.gpu_tier} failed ({reason2}); "
                        f"releasing 1st {step.gpu_tier} and trying next tier...",
                        flush=True,
                    )
                    w1.stop()
                    continue
                print(
                    f"[colab_run] 2nd {step.gpu_tier} unavailable ({reason2}); "
                    f"keeping live matched 1x {step.gpu_tier} cohort.",
                    flush=True,
                )

        # Bootstrap all allocated workers in parallel and verify identical hardware/precision cohort.
        try:
            provenances: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=len(pool)) as ex:
                futs = {ex.submit(w.arm_watchdog_and_bootstrap): w for w in pool}
                for fut in as_completed(futs):
                    provenances.append(fut.result())
            provenances.sort(key=lambda rec: int(rec.get("slot_index", 0)))
            cohort = assert_cohort_homogeneity(
                provenances,
                expected_tier=step.gpu_tier,
                expect_bf16=step.expect_bf16,
            )
            cohort["allocation_failures_before_success"] = tried_failures
            return pool, cohort
        except Exception:
            for w in pool:
                w.stop()
            raise

    details = "; ".join(tried_failures) or "no tiers in ladder"
    raise RuntimeError(f"Unable to allocate any matched Colab GPU cohort: {details}")


def check_colab_sessions_clean() -> tuple[int, list[dict[str, str | None]], str]:
    rc, out = run_with_hard_timeout(
        ["colab", "sessions"],
        timeout_seconds=30,
        env=_local_cpu_env(),
        capture=True,
    )
    rows = _parse_colab_sessions_output(out) if rc == 0 else []
    return rc, rows, out


def reap_slider_sessions(root: Path) -> int:
    """Stop lingering Colab sessions tracked under ``runs/colab-pr748/*/*.colab.json`` and default config."""
    runs_base = root / "runs" / "colab-pr748"
    stopped = 0
    if runs_base.is_dir():
        for cfg in sorted(runs_base.glob("*/*.colab.json")):
            try:
                data = json.loads(cfg.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            for sess_name in list(data.keys()):
                print(f"[reap] Stopping {sess_name} from {cfg}...", flush=True)
                rc, _ = run_with_hard_timeout(
                    ["colab", "--config", str(cfg), "stop", "-s", str(sess_name)],
                    timeout_seconds=30,
                    env=_local_cpu_env(),
                )
                if rc == 0:
                    stopped += 1
    rc, rows, out = check_colab_sessions_clean()
    for row in rows:
        name = row.get("name")
        if name:
            print(f"[reap] Stopping default-config session {name}...", flush=True)
            run_with_hard_timeout(
                ["colab", "stop", "-s", name],
                timeout_seconds=30,
                env=_local_cpu_env(),
            )
    rc2, rows2, out2 = check_colab_sessions_clean()
    print(f"[reap] Stopped {stopped} isolated session(s). Server sessions now: {len(rows2)}", flush=True)
    if out2.strip():
        print(out2.strip(), flush=True)
    return 0 if (rc == 0 and rc2 == 0 and len(rows2) == 0) else 1


def aggregate_downloaded_results(
    run_dir: Path,
    *,
    cohort: dict[str, Any],
    task_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Collect downloaded JSON receipts from ``run_dir/results/`` into a unified summary + leaderboard."""
    results_root = run_dir / "results"
    exp_payloads: dict[str, Any] = {}
    merged_exp_results: dict[str, dict[str, Any]] = {}
    if results_root.is_dir():
        for exp_dir in sorted(results_root.iterdir()):
            if not exp_dir.is_dir():
                continue
            json_files = sorted(
                p for p in exp_dir.rglob("*.json") if p.name != "vm_provenance.json"
            )
            loaded: dict[str, Any] = {}
            for jf in json_files:
                try:
                    doc = json.loads(jf.read_text(encoding="utf-8"))
                    loaded[str(jf.relative_to(exp_dir))] = doc
                    if (
                        isinstance(doc, dict)
                        and jf.parent == exp_dir
                        and jf.stem.startswith("exp")
                        and "verdict" in doc
                    ):
                        merged_exp_results[str(doc.get("experiment_id") or jf.stem)] = doc
                except Exception as exc:
                    loaded[str(jf.relative_to(exp_dir))] = {"parse_error": str(exc)}
            exp_payloads[exp_dir.name] = loaded

    leaderboard_md = ""
    if merged_exp_results:
        try:
            from experiments.slider_laws.common import format_leaderboard

            leaderboard_md = format_leaderboard(merged_exp_results)
        except Exception as exc:
            leaderboard_md = f"<!-- format_leaderboard error: {exc} -->"

    summary = {
        "schema_version": 1,
        "generated_utc": utc_stamp(),
        "run_dir": str(run_dir),
        "cohort": cohort,
        "tasks": task_records,
        "all_rc_zero": all(t["run_rc"] == 0 and t["download_rc"] == 0 for t in task_records),
        "results": merged_exp_results,
        "experiment_outputs": exp_payloads,
    }
    (run_dir / "combined_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        f"# Colab Slider Laws Run Summary ({run_dir.name})",
        "",
        f"- **GPU Cohort:** `{cohort.get('gpu_name')}` (tier `{cohort.get('gpu_tier')}`, "
        f"SM `{cohort.get('compute_cap')}`, precision `{cohort.get('precision_cohort')}`, "
        f"workers `{len(cohort.get('workers', []))}`)",
        f"- **Logs:** `tail -f {run_dir}/gpu*.log`",
        "",
        "| Exp | Worker | GPU | Precision | Run RC | Download RC | Elapsed (s) | Files |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rec in sorted(task_records, key=lambda r: str(r["exp_id"])):
        lines.append(
            f"| `{rec['exp_id']}` | `{rec['worker_name']}` | `{rec['gpu_name']}` | "
            f"`{rec['precision_cohort']}` | `{rec['run_rc']}` | `{rec['download_rc']}` | "
            f"{rec['elapsed_seconds']:.1f} | {len(rec['extracted_files'])} |"
        )
    if leaderboard_md:
        lines.extend(["", "## Scientific Leaderboard", "", leaderboard_md])
        (run_dir / "leaderboard.md").write_text(leaderboard_md + "\n", encoding="utf-8")
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=WORKTREE_ROOT, help="ParticleGAN worktree root")
    p.add_argument(
        "--experiments",
        default=",".join(DEFAULT_EXPERIMENT_ORDER),
        help="Comma-separated experiment ids to run (default heaviest-first: 2,3,6,4,5,1,7)",
    )
    p.add_argument(
        "--shards",
        default=None,
        help="Optional explicit semicolon-separated worker shards, e.g. '2,1,4;3,5,6,7'",
    )
    p.add_argument(
        "--gpu",
        default="auto",
        help="auto (matched cohort ladder: 2x L4->A100->H100->G4->1x BF16->T4) or pinned L4|A100|H100|G4|T4",
    )
    p.add_argument("--workers", type=int, default=2, help="Max parallel matched Colab GPU VMs (default: 2)")
    p.add_argument("--require-bf16", action="store_true", help="Refuse FP32 T4 fallback if BF16 tiers fail")
    p.add_argument(
        "--strict-two-gpus",
        action="store_true",
        help="Do not accept a 1-GPU BF16 pool while higher 2-GPU tiers remain untried",
    )
    p.add_argument("--smoke", action="store_true", help="Pass --smoke to experiments/slider_laws/run.py")
    p.add_argument("--recipe", default="unified_v20", help="Recipe preset forwarded to run.py (default: unified_v20)")
    p.add_argument("--seed", type=int, default=0, help="Protocol seed forwarded to run.py (default: 0)")
    p.add_argument("--arms", default=None, help="Optional comma-separated arm filter forwarded to run.py")
    p.add_argument("--label", default="stock-v20", help="Run label prefix for runs/colab-pr748/<label>-<ts>")
    p.add_argument("--run-dir", type=Path, default=None, help="Override local gitignored output directory")
    p.add_argument("--repo-url", default=DEFAULT_REPO_URL, help="Git remote URL cloned on Colab VMs")
    p.add_argument("--assign-retries", type=int, default=None, help="COLAB_CLI_ASSIGN_RETRIES (auto:3, pinned:12)")
    p.add_argument("--retry-backoff", type=float, default=15.0, help="COLAB_CLI_RETRY_BACKOFF seconds")
    p.add_argument("--stagger-seconds", type=float, default=8.0, help="Delay between GPU1 and GPU2 allocation")
    p.add_argument("--boot-timeout", type=int, default=210, help="Minimum colab new hard timeout in seconds")
    p.add_argument("--max-minutes", type=int, default=90, help="VM watchdog hard max uptime in minutes")
    p.add_argument("--idle-grace-minutes", type=int, default=10, help="VM watchdog post-job idle grace")
    p.add_argument("--stall-minutes", type=int, default=25, help="VM watchdog log stall timeout")
    p.add_argument("--exp-timeout-seconds", type=int, default=1800, help="Per-experiment SSH timeout")
    p.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Extra CLI token forwarded verbatim to experiments/slider_laws/run.py (repeatable)",
    )
    p.add_argument("--dry-run", action="store_true", help="Print plan, cohort ladder, and sync stats without renting GPUs")
    p.add_argument("--status", action="store_true", help="Show active Colab sessions and compute-unit balance")
    p.add_argument("--reap", action="store_true", help="Stop all lingering Colab sessions from runs/colab-pr748 and default config")
    return p


def main(argv: list[str] | None = None) -> int:
    def _handle_signal(signum: int, _frame: Any) -> None:
        print(f"\n[colab_run] Signal {signum} received; releasing all active Colab VMs...", file=sys.stderr, flush=True)
        _SESSION_REGISTRY.stop_all()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    parser = build_parser()
    args = parser.parse_args(argv)
    root = args.root.resolve()

    if args.status:
        rc1, out1 = run_with_hard_timeout(["colab", "sessions"], timeout_seconds=30, env=_local_cpu_env(), capture=True)
        rc2, out2 = run_with_hard_timeout(["colab", "usage"], timeout_seconds=30, env=_local_cpu_env(), capture=True)
        print(out1.strip())
        print(out2.strip())
        return 0 if (rc1 == 0 and rc2 == 0) else 1

    if args.reap:
        return reap_slider_sessions(root)

    gpu_mode = normalize_gpu_choice(args.gpu)
    experiments = parse_experiments_arg(args.experiments)
    shards = parse_shards_arg(args.shards)
    if shards is not None:
        flat_shards = [item for grp in shards for item in grp]
        experiments = flat_shards

    ladder = build_allocation_ladder(
        gpu_mode,
        workers=args.workers,
        require_bf16=args.require_bf16,
        strict_two_gpus=args.strict_two_gpus,
    )
    assign_retries = args.assign_retries if args.assign_retries is not None else (3 if gpu_mode == "auto" else 12)

    run_stamp = run_id_stamp()
    safe_label = "".join(ch if (ch.isalnum() or ch in "-_") else "-" for ch in args.label).strip("-") or "run"
    run_dir = (args.run_dir.resolve() if args.run_dir else (root / "runs" / "colab-pr748" / f"{safe_label}-{run_stamp}"))

    payload = prepare_worktree_payload(root, run_dir, write_files=not args.dry_run)
    plan = {
        "worktree_root": str(root),
        "run_dir": str(run_dir),
        "tail_command": f"tail -f {run_dir}/gpu*.log",
        "gpu_mode": gpu_mode,
        "workers": args.workers,
        "require_bf16": args.require_bf16,
        "strict_two_gpus": args.strict_two_gpus,
        "assign_retries": assign_retries,
        "retry_backoff": args.retry_backoff,
        "effective_boot_timeout": _effective_boot_timeout(args.boot_timeout, assign_retries, args.retry_backoff),
        "experiments": experiments,
        "shards": shards,
        "recipe": args.recipe,
        "seed": int(args.seed),
        "arms": args.arms,
        "smoke": args.smoke,
        "extra_args": args.extra_arg,
        "allocation_ladder": [
            {
                "gpu_tier": a.gpu_tier,
                "target_workers": a.target_workers,
                "expect_bf16": a.expect_bf16,
                "cohort_tag": a.cohort_tag,
            }
            for a in ladder
        ],
        "payload": {
            "branch": payload["branch"],
            "sha": payload["sha"],
            "pushed": payload["pushed"],
            "dirty_file_count": payload["dirty_file_count"],
            "deleted_file_count": len(payload["deleted_files"]),
        },
    }

    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[colab_run] Run directory (gitignored): {run_dir}", flush=True)
    print(f"[colab_run] Tail live logs: {plan['tail_command']}", flush=True)

    run_tag = run_stamp[-6:]
    pool: list[SliderColabWorker] = []
    task_records: list[dict[str, Any]] = []
    cohort: dict[str, Any] = {}
    records_lock = threading.Lock()

    try:
        pool, cohort = provision_matched_pool(
            run_dir=run_dir,
            run_tag=run_tag,
            repo_url=args.repo_url,
            payload=payload,
            gpu_mode=gpu_mode,
            workers=args.workers,
            require_bf16=args.require_bf16,
            strict_two_gpus=args.strict_two_gpus,
            assign_retries=assign_retries,
            retry_backoff=args.retry_backoff,
            stagger_seconds=args.stagger_seconds,
            boot_timeout=args.boot_timeout,
            max_minutes=args.max_minutes,
            idle_grace_minutes=args.idle_grace_minutes,
            stall_minutes=args.stall_minutes,
            exp_timeout_seconds=args.exp_timeout_seconds,
        )
        (run_dir / "cohort_provenance.json").write_text(
            json.dumps(cohort, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            f"[colab_run] Matched pool ready: {len(pool)}x {cohort['gpu_name']} "
            f"(SM {cohort['compute_cap']}, precision={cohort['precision_cohort']})",
            flush=True,
        )

        if shards is not None and len(shards) == len(pool):
            worker_queues: list[stdlib_queue.Queue[str]] = []
            for grp in shards:
                q: stdlib_queue.Queue[str] = stdlib_queue.Queue()
                for exp_id in grp:
                    q.put(exp_id)
                worker_queues.append(q)

            def _run_worker_pinned(idx: int, worker: SliderColabWorker) -> None:
                q = worker_queues[idx]
                while True:
                    try:
                        exp_id = q.get_nowait()
                    except stdlib_queue.Empty:
                        break
                    rec = worker.run_experiment(
                        exp_id,
                        smoke=args.smoke,
                        recipe=args.recipe,
                        seed=args.seed,
                        arms=args.arms,
                        extra_args=args.extra_arg,
                    )
                    with records_lock:
                        task_records.append(rec)
                worker.mark_done_and_stop()

            with ThreadPoolExecutor(max_workers=len(pool)) as ex:
                futs = [ex.submit(_run_worker_pinned, idx, w) for idx, w in enumerate(pool)]
                for fut in as_completed(futs):
                    fut.result()
        else:
            shared_q: stdlib_queue.Queue[str] = stdlib_queue.Queue()
            for exp_id in experiments:
                shared_q.put(exp_id)

            def _run_worker_shared(worker: SliderColabWorker) -> None:
                while True:
                    try:
                        exp_id = shared_q.get_nowait()
                    except stdlib_queue.Empty:
                        break
                    rec = worker.run_experiment(
                        exp_id,
                        smoke=args.smoke,
                        recipe=args.recipe,
                        seed=args.seed,
                        arms=args.arms,
                        extra_args=args.extra_arg,
                    )
                    with records_lock:
                        task_records.append(rec)
                worker.mark_done_and_stop()

            with ThreadPoolExecutor(max_workers=len(pool)) as ex:
                futs = [ex.submit(_run_worker_shared, w) for w in pool]
                for fut in as_completed(futs):
                    fut.result()
    finally:
        for w in pool:
            w.stop()
        _SESSION_REGISTRY.stop_all()
        sess_rc, active_rows, _ = check_colab_sessions_clean()
        print(
            f"[colab_run] Post-run Colab session check: rc={sess_rc}, active_sessions={len(active_rows)}",
            flush=True,
        )
        if active_rows:
            print(
                "[colab_run] WARNING: active Colab session(s) still detected; run --reap immediately!",
                file=sys.stderr,
                flush=True,
            )

    summary = aggregate_downloaded_results(run_dir, cohort=cohort, task_records=task_records)
    print(f"[colab_run] Summary written to {run_dir / 'summary.md'} and {run_dir / 'combined_summary.json'}", flush=True)
    return 0 if summary["all_rc_zero"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
