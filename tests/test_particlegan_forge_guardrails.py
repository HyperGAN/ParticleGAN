"""Tests for particlegan_forge ergonomics & scientific guardrails:

1. Decoupled per-family-module hashing & dynamic importlib dispatch.
2. Multi-GPU-safe ``run`` (--no-compile + atomic report/receipt/gif writes).
3. Empirical train-split Bayes sanity controls alongside ``oracle``.
4. 100% backward compatibility for legacy single-file suites & receipts.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import types

import pytest

from particlegan_forge import (
    CandidateSpec,
    EmpiricalBaselineSpec,
    ForgeRegistry,
    ForgeWorkspace,
    MetricBound,
    TaskSpec,
    TierSpec,
    TierView,
    adapter_files_digest,
    atomic_bytes,
    atomic_text,
    candidate_implementation,
    check_empirical_baseline,
    dispatch_family_entrypoint,
    import_family_module,
    render_training_gif,
    resolve_device,
    resolve_family_module_name,
    stable_hash,
    validate_family_module_name,
    validate_task_controls,
)
from particlegan_forge.__main__ import main as cli_main
from particlegan_forge.tiers import adapter_source_digest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _task(task_id: str = "t1", adapter: str = "toy", **kw) -> TaskSpec:
    base = dict(
        id=task_id,
        description="guardrail test task",
        adapter=adapter,
        steps=4,
        observations=4,
        minimum_stable_checks=2,
        thresholds=[MetricBound("score", ">=", 0.5)],
    )
    base.update(kw)
    return TaskSpec(**base)


def _ok_adapter(score: float = 1.0):
    def adapter(*, task, candidate, streams, attempt_dir, workspace_root, device, steps_override, log_event):
        steps = int(steps_override) if steps_override is not None else int(task.steps)
        obs = [{"step": s, "metrics": {"score": score}} for s in task.observation_steps()[:steps]]
        return {
            "observations": obs,
            "all_finite": True,
            "unintended_rng_deviations": 0,
            "completed_steps": steps,
        }

    return adapter


# =============================================================================
# 1. Decoupled per-family-module hashing & dynamic importlib dispatch
# =============================================================================


def test_decoupled_family_module_hashing_adding_round7_never_stales_prior_receipts(tmp_path, monkeypatch):
    pkg_name = f"pgf_decoupled_suite_{os.getpid()}"
    pkg_dir = tmp_path / pkg_name
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "datasets.py").write_text("DATASET_VERSION = 1\n", encoding="utf-8")
    (pkg_dir / "evaluators.py").write_text("EVAL_VERSION = 1\n", encoding="utf-8")
    (pkg_dir / "families.py").write_text(
        textwrap.dedent(
            """
            def train_family_task(task, candidate):
                return {"score": 0.90, "round": 0}
            """
        ),
        encoding="utf-8",
    )
    (pkg_dir / "families_round1.py").write_text(
        textwrap.dedent(
            """
            def train_family_task(task, candidate):
                return {"score": 0.95, "round": 1}
            """
        ),
        encoding="utf-8",
    )
    (pkg_dir / "suite.py").write_text(
        textwrap.dedent(
            f"""
            from pathlib import Path
            from particlegan_forge import ForgeRegistry, dispatch_family_entrypoint

            CORE_FILES = ("datasets.py", "evaluators.py", "suite.py")
            REGISTRY = ForgeRegistry()

            @REGISTRY.adapter(
                "stage2",
                source_files=CORE_FILES,
                family_package={pkg_name!r},
                default_family_module="families.py",
            )
            def run_stage2(*, task, candidate, streams, attempt_dir, workspace_root, device, steps_override, log_event):
                train_fn = dispatch_family_entrypoint(
                    candidate,
                    package={pkg_name!r},
                    entrypoint="train_family_task",
                    default="families.py",
                )
                out = train_fn(task, candidate)
                return {{
                    "observations": [{{"step": s, "metrics": {{"score": out["score"]}}}} for s in task.observation_steps()],
                    "all_finite": True,
                    "unintended_rng_deviations": 0,
                    "completed_steps": task.steps,
                    "artifacts": {{"round": out["round"]}},
                }}
            """
        ),
        encoding="utf-8",
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        import importlib

        suite_mod = importlib.import_module(f"{pkg_name}.suite")
        ws = ForgeWorkspace(tmp_path / "ws", registry=suite_mod.REGISTRY)
        core_digest_before = adapter_files_digest(pkg_dir, suite_mod.CORE_FILES, strict=True)
        adapter_digest_before = suite_mod.REGISTRY.adapter_digest("stage2")

        ws.register_task(_task("t1", adapter="stage2", host_definition={"implementation": core_digest_before}))
        ws.register_view(TierView.from_tiers(id="v", goal="lm", tiers=[TierSpec(tier=1, required=["t1"])]))
        cand_r0 = CandidateSpec(
            id="r0-base",
            technique="R0",
            changed_factors=["baseline"],
            recipe_overrides={"family": "r0"},
        )
        cand_r1 = CandidateSpec(
            id="r1-h1",
            technique="R1",
            changed_factors=["h1"],
            recipe_overrides={"family": "h1", "family_module": "families_round1.py"},
        )
        ws.register_candidate(cand_r0)
        ws.register_candidate(cand_r1)

        rec0 = ws.run_task("r0-base", "t1")
        rec1 = ws.run_task("r1-h1", "t1")
        assert rec0["verdict"] == "PASS" and rec1["verdict"] == "PASS"
        assert list(rec0["binding"]["candidate_implementation"]) == ["families.py"]
        assert list(rec1["binding"]["candidate_implementation"]) == ["families_round1.py"]
        assert rec0["artifacts"]["candidate_implementation"] == candidate_implementation(
            cand_r0, pkg_dir, default="families.py"
        )
        assert rec1["artifacts"]["candidate_implementation"] == candidate_implementation(
            cand_r1, pkg_dir, default="families.py"
        )
        assert ws.qualify("r0-base", "v")["eligible"] is True
        assert ws.qualify("r1-h1", "v")["eligible"] is True

        # Unregistered workspace still reads PASS with adapter_source_verified=False,
        # while a registered adapter without family_package detects binding-schema mismatch.
        unreg_q = ForgeWorkspace(tmp_path / "ws").qualify("r0-base", "v")
        assert unreg_q["status"] == "PASS"
        assert unreg_q["adapter_source_verified"] is False
        assert unreg_q["eligible"] is False

        legacy_reg = ForgeRegistry()
        legacy_reg.adapter("stage2")(_ok_adapter(0.9))
        mismatch_q = ForgeWorkspace(tmp_path / "ws", registry=legacy_reg).qualify("r0-base", "v")
        assert mismatch_q["tiers"][1]["tasks"]["t1"]["status"] == "NOT_RUN"
        assert "candidate_implementation" in mismatch_q["tiers"][1]["tasks"]["t1"]["reason"]

        # Add a brand-new Round-7 module mid-process WITHOUT editing suite.py!
        (pkg_dir / "families_round7.py").write_text(
            textwrap.dedent(
                """
                def train_family_task(task, candidate):
                    return {"score": 0.99, "round": 7}
                """
            ),
            encoding="utf-8",
        )
        cand_r7 = CandidateSpec(
            id="r7-new",
            technique="R7",
            changed_factors=["round7"],
            recipe_overrides={"family": "r7", "family_module": "families_round7.py"},
        )
        ws.register_candidate(cand_r7)

        # Adding families_round7.py must NOT alter adapter/core digests or stale Round 0 / Round 1!
        assert adapter_files_digest(pkg_dir, suite_mod.CORE_FILES, strict=True) == core_digest_before
        assert suite_mod.REGISTRY.adapter_digest("stage2") == adapter_digest_before
        assert ws.qualify("r0-base", "v")["status"] == "PASS"
        assert ws.qualify("r0-base", "v")["eligible"] is True
        assert ws.qualify("r1-h1", "v")["status"] == "PASS"
        assert ws.qualify("r1-h1", "v")["eligible"] is True

        # Dynamic importlib dispatch loads the newly created families_round7.py immediately!
        rec7 = ws.run_task("r7-new", "t1")
        assert rec7["verdict"] == "PASS"
        assert rec7["artifacts"]["round"] == 7
        assert list(rec7["binding"]["candidate_implementation"]) == ["families_round7.py"]
        assert ws.qualify("r7-new", "v")["eligible"] is True

        # Mutating ONLY families_round1.py must invalidate ONLY Round 1, never Round 0 or Round 7!
        r1_file = pkg_dir / "families_round1.py"
        r1_file.write_text(r1_file.read_text(encoding="utf-8") + "\n# edited round 1\n", encoding="utf-8")
        q0 = ws.qualify("r0-base", "v")
        q1 = ws.qualify("r1-h1", "v")
        q7 = ws.qualify("r7-new", "v")
        assert q0["status"] == "PASS" and q0["eligible"] is True
        assert q7["status"] == "PASS" and q7["eligible"] is True
        assert q1["tiers"][1]["tasks"]["t1"]["status"] == "NOT_RUN"
        assert "candidate_implementation" in q1["tiers"][1]["tasks"]["t1"]["reason"]

        # Deleting families_round1.py degrades qualify gracefully without breaking other candidates;
        # run_task fails fast with FileNotFoundError.
        r1_file.unlink()
        q1_missing = ws.qualify("r1-h1", "v")
        assert q1_missing["tiers"][1]["tasks"]["t1"]["status"] == "NOT_RUN"
        assert "missing candidate family module" in q1_missing["tiers"][1]["tasks"]["t1"]["reason"]
        assert ws.qualify("r7-new", "v")["status"] == "PASS"
        with pytest.raises(FileNotFoundError, match="families_round1.py"):
            ws.run_task("r1-h1", "t1")

        # Editing a declared core adapter file (evaluators.py) MUST change adapter_source_sha256
        # and invalidate all receipts bound to that adapter.
        (pkg_dir / "evaluators.py").write_text("EVAL_VERSION = 2\n", encoding="utf-8")
        assert suite_mod.REGISTRY.adapter_digest("stage2") != adapter_digest_before
        for cid in ("r0-base", "r7-new"):
            outcome = ws.qualify(cid, "v")["tiers"][1]["tasks"]["t1"]
            assert outcome["status"] == "NOT_RUN"
            assert "adapter_source_sha256" in outcome["reason"]
    finally:
        for mod_key in list(sys.modules):
            if mod_key == pkg_name or mod_key.startswith(pkg_name + "."):
                sys.modules.pop(mod_key, None)


def test_decoupled_family_module_validation_and_security(tmp_path, monkeypatch):
    for bad in ("../evil.py", "/etc/passwd", "sub/mod.py", "families.pyc", ".hidden.py", "123bad.py", ""):
        with pytest.raises(ValueError):
            validate_family_module_name(bad)

    bad_cand = CandidateSpec(
        id="bad",
        technique="bad",
        changed_factors=["x"],
        recipe_overrides={"family_module": "../escape.py"},
    )
    with pytest.raises(ValueError, match="invalid family_module"):
        resolve_family_module_name(bad_cand)

    int_cand = CandidateSpec(
        id="bad2",
        technique="bad2",
        changed_factors=["x"],
        recipe_overrides={"family_module": 123},
    )
    with pytest.raises(ValueError, match="must be a string"):
        resolve_family_module_name(int_cand)

    # source_files must reject path traversal and overlap with family modules
    with pytest.raises(ValueError, match="relative"):
        adapter_files_digest(tmp_path, ("../outside.py",))
    with pytest.raises(ValueError, match="decoupled"):
        reg = ForgeRegistry()
        reg.adapter("a", source_files=("suite.py", "families.py"), default_family_module="families.py")

    # family_map and missing entrypoint handling
    pkg_name = f"pgf_map_pkg_{os.getpid()}"
    pkg_dir = tmp_path / pkg_name
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "families_special.py").write_text("VALUE = 42\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        cand = CandidateSpec(
            id="mapped",
            technique="m",
            changed_factors=["m"],
            recipe_overrides={"family": "special"},
        )
        assert resolve_family_module_name(cand, family_map={"special": "families_special.py"}) == "families_special.py"
        mod = import_family_module(cand, package=pkg_name, family_map={"special": "families_special.py"})
        assert mod.VALUE == 42
        with pytest.raises(AttributeError, match="train_family_task"):
            dispatch_family_entrypoint(cand, package=pkg_name, family_map={"special": "families_special.py"})
    finally:
        for mod_key in list(sys.modules):
            if mod_key == pkg_name or mod_key.startswith(pkg_name + "."):
                sys.modules.pop(mod_key, None)


def test_backward_compatibility_legacy_receipts_unchanged_without_opt_in(tmp_path):
    """Callers NOT opting into per-family-module hashing or empirical baselines keep identical schemas & digests."""
    reg = ForgeRegistry()
    fn = _ok_adapter(1.0)
    reg.adapter("lm_stage2")(fn)

    ws = ForgeWorkspace(tmp_path, registry=reg)
    task = _task("t1", adapter="lm_stage2")
    # Candidate already carries family_module in recipe_overrides (just like existing lm_forge receipts!),
    # yet adapter did NOT opt into family_dir/family_package.
    cand = CandidateSpec(
        id="lm-r1-h1",
        technique="H1",
        changed_factors=["h1"],
        recipe_overrides={"family": "h1_frozen_a0", "family_module": "families_round1.py"},
    )
    ws.register_task(task)
    ws.register_candidate(cand)
    ws.register_view(TierView.from_tiers(id="v", goal="lm", tiers=[TierSpec(tier=1, required=["t1"])]))

    # TaskSpec without empirical_baseline must NOT add any new key to evaluation dict
    t_dict = task.to_dict()
    assert "empirical_baseline" not in t_dict["evaluation"]
    assert stable_hash(t_dict) == stable_hash(TaskSpec.from_dict(t_dict).to_dict())

    # Legacy 5-arg _binding call (as used by LMForgeWorkspace / EmbedForgeWorkspace) stays bit-identical
    legacy_binding = ws._binding(task, cand, "cpu", 0, adapter_source_digest(fn))
    assert set(legacy_binding.keys()) == {
        "namespace",
        "task_fingerprint",
        "candidate_fingerprint",
        "rng_version",
        "engine_source_sha256",
        "adapter_source_sha256",
        "device",
        "seed",
    }
    assert "candidate_implementation" not in legacy_binding

    receipt = ws.run_task("lm-r1-h1", "t1")
    assert receipt["verdict"] == "PASS"
    assert receipt["binding"] == legacy_binding
    assert receipt["cohort_key"] == stable_hash(legacy_binding)
    assert "candidate_implementation" not in receipt["artifacts"]
    assert ws.qualify("lm-r1-h1", "v")["eligible"] is True

    # Unregistered workspace qualification preserves adapter_source_verified=False behavior
    unreg_q = ForgeWorkspace(tmp_path).qualify("lm-r1-h1", "v")
    assert unreg_q["status"] == "PASS"
    assert unreg_q["adapter_source_verified"] is False
    assert unreg_q["eligible"] is False


# =============================================================================
# 2. Multi-GPU-safe `run` (--no-compile + atomic report/receipt/gif writes)
# =============================================================================


def test_cli_and_api_run_no_compile_skips_shared_reports_while_default_compiles(tmp_path, capsys, monkeypatch):
    provider_name = f"pgf_nocompile_provider_{os.getpid()}"
    mod = types.ModuleType(provider_name)
    reg = ForgeRegistry()
    reg.adapter("toy")(_ok_adapter(0.9))
    mod.REGISTRY = reg
    monkeypatch.setitem(sys.modules, provider_name, mod)

    ws = ForgeWorkspace(tmp_path, registry=reg)
    ws.register_task(_task("t1"))
    ws.register_view(TierView.from_tiers(id="v", goal="toy", tiers=[TierSpec(tier=1, required=["t1"])]))
    ws.register_candidate(CandidateSpec(id="c1", technique="C1", changed_factors=["a"]))
    ws.register_candidate(CandidateSpec(id="c2", technique="C2", changed_factors=["b"]))

    report_files = [
        ws.reports_dir / "leaderboard.md",
        ws.reports_dir / "EXPERIMENTS_BY_TIER.md",
        ws.reports_dir / "EXPERIMENT_MEMORY.md",
    ]

    # 1. API ws.run(..., no_compile=True) writes receipt only, zero shared reports
    q1 = ws.run("c1", "v", no_compile=True)
    assert q1["status"] == "PASS"
    assert ws._receipt_path("c1", "t1", "cpu").is_file()
    assert not any(p.exists() for p in report_files)

    # 2. CLI `run --no-compile` writes receipt only, zero shared reports
    rc = cli_main(["--root", str(tmp_path), "--provider", provider_name, "run", "c2", "--view", "v", "--no-compile"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["status"] == "PASS"
    assert ws._receipt_path("c2", "t1", "cpu").is_file()
    assert not any(p.exists() for p in report_files)

    # 3. CLI `run --task t1 --steps-override 2 --no-compile` skips canonical receipt & shared reports
    ws.register_candidate(CandidateSpec(id="c3", technique="C3", changed_factors=["c"]))
    rc = cli_main(
        [
            "--root",
            str(tmp_path),
            "--provider",
            provider_name,
            "run",
            "c3",
            "--task",
            "t1",
            "--steps-override",
            "2",
            "--no-compile",
        ]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["completed_steps"] == 2
    assert (ws.queue_root / "c3" / "t1" / "receipt.json").is_file()
    assert not ws._receipt_path("c3", "t1", "cpu").exists()
    assert not any(p.exists() for p in report_files)

    # 4. ws.run_tier(...) stays backward compatible (does not compile shared reports on its own)
    ws.run_tier("c1", "v")
    assert not any(p.exists() for p in report_files)

    # 5. Default ws.run("c1", "v") (no_compile=False) DOES compile shared reports
    ws.run("c1", "v")
    assert all(p.is_file() for p in report_files)
    board = (ws.reports_dir / "leaderboard.md").read_text(encoding="utf-8")
    assert "`c1`" in board and "`c2`" in board

    # 6. CLI device validation supports cuda:N and rejects malformed cuda:abc / cpu:0
    assert resolve_device("cuda:0") == "cuda"
    assert resolve_device("cuda:1") == "cuda"
    for bad_dev in ("cuda:abc", "cuda:", "cpu:0", "tpu"):
        with pytest.raises(ValueError, match="unsupported device"):
            resolve_device(bad_dev)
        rc_bad = cli_main(["--root", str(tmp_path), "board", "--view", "v", "--device", bad_dev])
        assert rc_bad == 2
        assert "unsupported device" in capsys.readouterr().err


def _write_subprocess_provider(path: Path) -> str:
    mod_name = "pgf_mp_provider"
    (path / f"{mod_name}.py").write_text(
        textwrap.dedent(
            """
            import time
            from particlegan_forge import ForgeRegistry

            REGISTRY = ForgeRegistry()

            @REGISTRY.adapter("toy")
            def run_toy(*, task, candidate, streams, attempt_dir, workspace_root, device, steps_override, log_event):
                steps = int(steps_override) if steps_override is not None else int(task.steps)
                # Slight deterministic delay to overlap concurrent workers
                time.sleep(0.02)
                log_event("step_done", steps=steps)
                return {
                    "observations": [{"step": s, "metrics": {"score": 0.95}} for s in task.observation_steps()[:steps]],
                    "all_finite": True,
                    "unintended_rng_deviations": 0,
                    "completed_steps": steps,
                }
            """
        ),
        encoding="utf-8",
    )
    return mod_name


def test_multiprocess_parallel_workers_no_compile_then_compile(tmp_path):
    provider = _write_subprocess_provider(tmp_path)
    ws = ForgeWorkspace(tmp_path)
    ws.register_task(_task("t1"))
    ws.register_view(TierView.from_tiers(id="v", goal="parallel", tiers=[TierSpec(tier=1, required=["t1"])]))
    cids = [f"gpu-cand-{i}" for i in range(4)]
    for cid in cids:
        ws.register_candidate(CandidateSpec(id=cid, technique=f"Tech-{cid}", changed_factors=[cid]))

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{tmp_path}" + (
        f"{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )

    # Launch 4 parallel worker processes using --no-compile (simulating concurrent GPUs)
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "particlegan_forge",
                "--root",
                str(tmp_path),
                "--provider",
                provider,
                "run",
                cid,
                "--view",
                "v",
                "--no-compile",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for cid in cids
    ]
    for proc, cid in zip(procs, cids, strict=True):
        out, err = proc.communicate(timeout=30)
        assert proc.returncode == 0, f"{cid} failed: {err}\n{out}"
        assert json.loads(out)["status"] == "PASS"

    # No shared report files created during parallel --no-compile worker runs
    for name in ("leaderboard.md", "EXPERIMENTS_BY_TIER.md", "EXPERIMENT_MEMORY.md"):
        assert not (ws.reports_dir / name).exists()

    # All receipts and locked events.jsonl lines are intact
    for cid in cids:
        rec = json.loads(ws._receipt_path(cid, "t1", "cpu").read_text(encoding="utf-8"))
        assert rec["verdict"] == "PASS"
    event_lines = (ws.queue_root / "events.jsonl").read_text(encoding="utf-8").strip().splitlines()
    parsed_events = [json.loads(line) for line in event_lines]
    assert {e["candidate"] for e in parsed_events} == set(cids)

    # Single post-run compile atomically generates all shared reports with every candidate
    comp = subprocess.run(
        [
            sys.executable,
            "-m",
            "particlegan_forge",
            "--root",
            str(tmp_path),
            "--provider",
            provider,
            "compile",
            "--view",
            "v",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert comp.returncode == 0, comp.stderr
    board = (ws.reports_dir / "leaderboard.md").read_text(encoding="utf-8")
    for cid in cids:
        assert f"`{cid}`" in board


def test_multiprocess_and_multithread_concurrent_compile_and_reads_never_race(tmp_path):
    """Concurrent writers (processes + threads) and continuous readers never hit FileNotFoundError or torn files."""
    provider = _write_subprocess_provider(tmp_path)
    reg = ForgeRegistry()
    reg.adapter("toy")(_ok_adapter(0.95))
    ws = ForgeWorkspace(tmp_path, registry=reg)
    ws.register_task(_task("t1"))
    ws.register_view(TierView.from_tiers(id="v", goal="race", tiers=[TierSpec(tier=1, required=["t1"])]))
    cids = [f"cand-{i}" for i in range(4)]
    for cid in cids:
        ws.register_candidate(CandidateSpec(id=cid, technique=f"T{cid}", changed_factors=[cid]))
    # Seed initial reports so reader thread starts immediately
    ws.run("cand-0", "v", no_compile=False)

    stop_reader = threading.Event()
    read_errors: list[str] = []
    reads_completed = 0

    def reader_loop():
        nonlocal reads_completed
        lb = ws.reports_dir / "leaderboard.md"
        ebt = ws.reports_dir / "EXPERIMENTS_BY_TIER.md"
        mem = ws.reports_dir / "EXPERIMENT_MEMORY.md"
        while not stop_reader.is_set():
            try:
                t_lb = lb.read_text(encoding="utf-8")
                t_ebt = ebt.read_text(encoding="utf-8")
                t_mem = mem.read_text(encoding="utf-8")
                if not t_lb.startswith("# Leaderboard") or not t_lb.endswith("\n"):
                    read_errors.append(f"torn leaderboard: {t_lb[:40]!r}")
                if not t_ebt.startswith("# Experiments by Tier") or not t_ebt.endswith("\n"):
                    read_errors.append(f"torn ebt: {t_ebt[:40]!r}")
                if not t_mem.startswith("# Experiment Memory") or not t_mem.endswith("\n"):
                    read_errors.append(f"torn mem: {t_mem[:40]!r}")
                reads_completed += 1
            except Exception as exc:
                read_errors.append(f"{type(exc).__name__}: {exc}")

    reader = threading.Thread(target=reader_loop, daemon=True)
    reader.start()

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{tmp_path}" + (
        f"{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )

    try:
        # Spawn 3 concurrent subprocesses running `run` WITHOUT --no-compile (each compiles shared reports!)
        procs = [
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "particlegan_forge",
                    "--root",
                    str(tmp_path),
                    "--provider",
                    provider,
                    "run",
                    cid,
                    "--view",
                    "v",
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for cid in cids[1:]
        ]

        # Simultaneously hammer compile_reports from 4 threads in this process
        def thread_compile(idx: int) -> int:
            local_ws = ForgeWorkspace(tmp_path, registry=reg)
            for _ in range(5):
                local_ws.compile_reports(view_id="v", device="cpu")
            return idx

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(thread_compile, i) for i in range(4)]
            for f in futs:
                f.result(timeout=30)

        for proc, cid in zip(procs, cids[1:], strict=True):
            out, err = proc.communicate(timeout=30)
            assert proc.returncode == 0, f"concurrent run {cid} failed: {err}\n{out}"
    finally:
        stop_reader.set()
        reader.join(timeout=5)

    assert reads_completed > 0
    assert read_errors == [], f"concurrent reader saw races: {read_errors[:5]}"

    # Zero stray temporary files or lockfiles in committed reports_dir
    report_entries = sorted(p.name for p in ws.reports_dir.iterdir())
    assert not any(name.startswith(".") for name in report_entries), report_entries
    assert (ws.queue_root / ".compile.lock").exists()

    # Final compile reflects all 4 candidates cleanly
    ws.compile_reports(view_id="v", device="cpu")
    board = (ws.reports_dir / "leaderboard.md").read_text(encoding="utf-8")
    for cid in cids:
        assert f"`{cid}`" in board


def test_custom_leaderboard_filename_atomic_and_cleanup_without_unlink(tmp_path, monkeypatch):
    reg = ForgeRegistry()
    reg.adapter("toy")(_ok_adapter(1.0))
    ws = ForgeWorkspace(tmp_path, registry=reg)
    ws.register_task(_task("t1"))
    ws.register_view(TierView.from_tiers(id="v", goal="custom", tiers=[TierSpec(tier=1, required=["t1"])]))
    ws.register_candidate(CandidateSpec(id="c1", technique="C1", changed_factors=["a"]))
    ws.run_task("c1", "t1")

    # Custom leaderboard filename writes directly atomically — never creates/unlinks leaderboard.md
    out = ws.compile_reports(view_id="v", leaderboard_filename="technique-inventory.md")
    assert Path(out["leaderboard"]) == ws.reports_dir / "technique-inventory.md"
    assert (ws.reports_dir / "technique-inventory.md").is_file()
    assert not (ws.reports_dir / "leaderboard.md").exists()
    assert "](technique-inventory.md)" in Path(out["experiment_memory"]).read_text(encoding="utf-8")

    # atomic_bytes preserves existing file & removes temp file if replace fails
    target = tmp_path / "important.txt"
    atomic_text(target, "original\n")

    def boom_replace(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", boom_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        atomic_bytes(target, b"corrupted\n")
    monkeypatch.undo()

    assert target.read_text(encoding="utf-8") == "original\n"
    leftover_temps = [p.name for p in tmp_path.iterdir() if p.name.startswith(".important.txt.")]
    assert leftover_temps == []

    # retier() archives atomically and preserves exact bytes
    raw_v1 = (ws.views_dir / "v.json").read_bytes()
    v2 = ws.retier("v", task_id="t1", new_tier=2, reason="promote task")
    assert v2.revision == 2
    assert (ws.view_history_dir / "v-v1.json").read_bytes() == raw_v1

    # render_training_gif writes atomically without leaving temp files
    import numpy as np

    gif_path = tmp_path / "media" / "goal.gif"
    frames = [
        {"step": 1, "passed": False, "metrics": {"score": 0.2}, "target_images": np.ones((1, 1, 4, 4)), "sample_images": np.zeros((1, 1, 4, 4))},
        {"step": 2, "passed": True, "metrics": {"score": 0.9}, "target_images": np.ones((1, 1, 4, 4)), "sample_images": np.ones((1, 1, 4, 4))},
    ]
    gif_meta = render_training_gif(frames, gif_path, task_id="t1", candidate_id="c1", verdict="PASS")
    assert gif_path.is_file() and gif_meta["frames"] == 2 and gif_meta["sha256"] is not None
    assert not any(p.name.startswith(".") for p in gif_path.parent.iterdir())


# =============================================================================
# 3. Empirical train-split Bayes sanity controls alongside `oracle`
# =============================================================================


def test_empirical_train_split_exposes_impossible_threshold_masked_by_val_oracle():
    """Exact lm_forge MIDI v1 vs v2 case: val-verbatim oracle scores 0.0 while train-vs-val floor is 0.497."""
    midi_v1 = TaskSpec(
        id="lm_t1_raw_midi_continuation",
        description="MIDI continuation with impossible sparse bigram JS threshold",
        adapter="lm_stage2",
        steps=1500,
        observations=6,
        minimum_stable_checks=2,
        thresholds=[
            MetricBound("midi_raw_event_valid", ">=", 0.90),
            MetricBound("midi_bigram_js", "<=", 0.25),
            MetricBound("midi_pitch_entropy", ">=", 0.55),
            MetricBound("midi_delta_diversity", ">=", 0.40),
        ],
    )

    oracle_metrics = {
        "midi_raw_event_valid": 1.0,
        "midi_bigram_js": 0.0,
        "midi_pitch_entropy": 0.92,
        "midi_delta_diversity": 0.85,
    }
    empirical_train_metrics = {
        "midi_raw_event_valid": 0.995,
        "midi_bigram_js": 0.497,
        "midi_pitch_entropy": 0.91,
        "midi_delta_diversity": 0.84,
    }
    destructive_metrics = {
        "unigram_shuffle": {
            "midi_raw_event_valid": 0.99,
            "midi_bigram_js": 0.72,
            "midi_pitch_entropy": 0.90,
            "midi_delta_diversity": 0.80,
        },
        "collapsed_mode": {
            "midi_raw_event_valid": 0.10,
            "midi_bigram_js": 1.0,
            "midi_pitch_entropy": 0.0,
            "midi_delta_diversity": 0.01,
        },
    }

    chk = check_empirical_baseline(midi_v1, empirical_train_metrics)
    assert chk["status"] == "FAIL"
    assert len(chk["impossible_bounds"]) == 1
    assert "midi_bigram_js <= 0.25" in chk["impossible_bounds"][0]
    js_bound = next(b for b in chk["bounds"] if b["metric"] == "midi_bigram_js")
    assert js_bound["status"] == "IMPOSSIBLE"
    assert js_bound["passed"] is False
    assert js_bound["margin"] == pytest.approx(-0.247)

    # Non-strict validate_task_controls flags masked_by_oracle=True & emits clear warnings
    report = validate_task_controls(
        midi_v1,
        oracle_metrics=oracle_metrics,
        empirical_metrics=empirical_train_metrics,
        destructive_metrics=destructive_metrics,
        strict_empirical=False,
    )
    assert report["oracle"]["verdict"] == "PASS"
    assert all(v["verdict"] == "FAIL" for v in report["destructive"].values())
    assert report["empirical_baseline"]["status"] == "FAIL"
    assert report["masked_by_oracle"] is True
    assert report["status"] == "WARN"
    assert any("oracle passed while empirical train-split baseline" in w for w in report["warnings"])

    # Strict mode turns the impossible threshold into a hard RuntimeError
    with pytest.raises(RuntimeError, match="midi_bigram_js <= 0.25"):
        validate_task_controls(
            midi_v1,
            oracle_metrics=oracle_metrics,
            empirical_metrics=empirical_train_metrics,
            destructive_metrics=destructive_metrics,
            strict_empirical=True,
        )

    # Calibrated MIDI v2 task: oracle=0.0, empirical train-vs-val=0.124 <= 0.16 (+22.5% headroom)
    midi_v2 = TaskSpec(
        id="lm_t1_raw_midi_continuation_v2",
        description="Calibrated key-invariant pitch-interval MIDI continuation",
        adapter="lm_stage2_midi_v2",
        steps=1500,
        observations=6,
        minimum_stable_checks=2,
        thresholds=[
            MetricBound("midi_raw_event_valid", ">=", 0.90),
            MetricBound("midi_interval_bigram_js", "<=", 0.16),
            MetricBound("midi_pitch_entropy", ">=", 0.55),
            MetricBound("midi_delta_diversity", ">=", 0.40),
        ],
    )
    report_v2 = validate_task_controls(
        midi_v2,
        oracle_metrics={
            "midi_raw_event_valid": 1.0,
            "midi_interval_bigram_js": 0.0,
            "midi_pitch_entropy": 0.92,
            "midi_delta_diversity": 0.85,
        },
        empirical_metrics={
            "midi_raw_event_valid": 0.995,
            "midi_interval_bigram_js": 0.124,
            "midi_pitch_entropy": 0.91,
            "midi_delta_diversity": 0.84,
        },
        destructive_metrics={
            "unigram_shuffle": {
                "midi_raw_event_valid": 0.99,
                "midi_interval_bigram_js": 0.2609,
                "midi_pitch_entropy": 0.90,
                "midi_delta_diversity": 0.80,
            }
        },
        strict_empirical=True,
    )
    assert report_v2["status"] == "PASS"
    assert report_v2["empirical_baseline"]["status"] == "PASS"
    assert report_v2["masked_by_oracle"] is False
    assert report_v2["warnings"] == []


def test_empirical_baseline_tight_bounds_operators_zero_invariants_and_nonfinite():
    # Tight threshold: 0.127 <= 0.13 has only 2.3% relative headroom (< 5% default)
    task = _task(
        "tight_task",
        thresholds=[
            MetricBound("js", "<=", 0.13),
            MetricBound("future_leakage", "<=", 0.0),
            MetricBound("log_lik", ">=", -2.0),
            MetricBound("exact_flag", "==", 1.0),
        ],
    )
    chk = check_empirical_baseline(
        task,
        {"js": 0.127, "future_leakage": 0.0, "log_lik": -1.5, "exact_flag": 1.0},
    )
    assert chk["status"] == "WARN"
    by_metric = {b["metric"]: b for b in chk["bounds"]}
    assert by_metric["js"]["status"] == "TIGHT"
    # Exact zero invariant (0.0 <= 0.0) must be OK, NOT spuriously TIGHT
    assert by_metric["future_leakage"]["status"] == "OK"
    assert by_metric["log_lik"]["status"] == "OK"
    assert by_metric["exact_flag"]["status"] == "OK"

    # Setting tight_margin_ratio=0.0 disables tightness warnings
    chk_relaxed = check_empirical_baseline(
        task,
        {"js": 0.127, "future_leakage": 0.0, "log_lik": -1.5, "exact_flag": 1.0},
        tight_margin_ratio=0.0,
    )
    assert chk_relaxed["status"] == "PASS"

    # Non-finite empirical metric grades FAIL and serializes cleanly
    chk_nan = check_empirical_baseline(task, {"js": float("nan")})
    assert chk_nan["status"] == "FAIL"
    assert "non-finite" in chk_nan["impossible_bounds"][0]
    json.dumps(chk_nan, allow_nan=False)

    # Empty metrics -> UNMEASURED
    chk_empty = check_empirical_baseline(task, {})
    assert chk_empty["status"] == "UNMEASURED"


def test_empirical_baseline_workspace_reports_and_cli_controls(tmp_path, capsys, monkeypatch):
    # 1. Legacy workspace without empirical_baseline preserves exact validate() & report output
    reg_legacy = ForgeRegistry()
    reg_legacy.adapter("toy")(_ok_adapter(1.0))
    ws_legacy = ForgeWorkspace(tmp_path / "legacy", registry=reg_legacy)
    ws_legacy.register_task(_task("t1"))
    ws_legacy.register_view(TierView.from_tiers(id="v", goal="g", tiers=[TierSpec(tier=1, required=["t1"])]))
    ws_legacy.register_candidate(CandidateSpec(id="c1", technique="C1", changed_factors=["a"]))
    val_legacy = ws_legacy.validate()
    assert set(val_legacy.keys()) == {"status", "namespace", "tasks", "views", "candidates", "training_launched"}
    out_legacy = ws_legacy.compile_reports(view_id="v")
    assert "Empirical Train-Split" not in Path(out_legacy["experiments_by_tier"]).read_text(encoding="utf-8")
    assert "Empirical train-split sanity" not in Path(out_legacy["leaderboard"]).read_text(encoding="utf-8")

    # 2. Opted-in workspace with EmpiricalBaselineSpec round-trip, warnings, reports, and live hooks
    provider_name = f"pgf_controls_provider_{os.getpid()}"
    mod = types.ModuleType(provider_name)
    reg = ForgeRegistry()
    reg.adapter("toy")(_ok_adapter(1.0))

    @reg.control("t_imp", "oracle")
    def _oracle(task):
        return {"js": 0.0}

    @reg.control("t_imp", "unigram_shuffle")
    def _shuffle(task):
        return {"js": 0.72}

    @reg.empirical_baseline("t_imp")
    def _emp_train(task, streams):
        import torch

        # Allowed: advance eval stream only
        torch.rand(1, generator=streams.generator("eval"))
        return {"js": 0.497}

    mod.REGISTRY = reg
    monkeypatch.setitem(sys.modules, provider_name, mod)

    ws = ForgeWorkspace(tmp_path / "opted", registry=reg)
    eb = EmpiricalBaselineSpec(
        name="train_vs_val_js",
        description="Real train split scored against validation split.",
        metrics={"js": 0.497},
        tight_margin_ratio=0.05,
        strict=False,
    )
    t_imp = _task("t_imp", thresholds=[MetricBound("js", "<=", 0.25)], empirical_baseline=eb)
    ws.register_task(t_imp)
    loaded_t = ws.load_tasks()["t_imp"]
    assert loaded_t.empirical_baseline == eb
    ws.register_view(TierView.from_tiers(id="v", goal="g", tiers=[TierSpec(tier=1, required=["t_imp"])]))
    ws.register_candidate(CandidateSpec(id="c1", technique="C1", changed_factors=["a"]))

    # validate() surfaces empirical_baseline_checks and warnings without crashing (strict=False)
    val = ws.validate()
    assert val["empirical_baseline_checks"]["t_imp"]["status"] == "FAIL"
    assert any("js <= 0.25" in w for w in val["warnings"])

    # compile_reports() renders empirical sanity warnings in leaderboard.md and EXPERIMENTS_BY_TIER.md
    rep = ws.compile_reports(view_id="v")
    lb_text = Path(rep["leaderboard"]).read_text(encoding="utf-8")
    ebt_text = Path(rep["experiments_by_tier"]).read_text(encoding="utf-8")
    assert "Empirical train-split sanity" in lb_text and "train_vs_val_js" in lb_text and "FAIL" in lb_text
    assert "## Empirical Train-Split Bayes Sanity Controls" in ebt_text and "0.497" in ebt_text

    # CLI `controls` (non-strict) exits 0 and emits masked_by_oracle=True
    rc = cli_main(["--root", str(ws.root), "--provider", provider_name, "controls"])
    assert rc == 0
    ctrl_out = json.loads(capsys.readouterr().out)
    assert ctrl_out["t_imp"]["oracle"]["verdict"] == "PASS"
    assert ctrl_out["t_imp"]["empirical_baseline"]["baseline_name"] == "train_vs_val_js"
    assert ctrl_out["t_imp"]["empirical_baseline"]["status"] == "FAIL"
    assert ctrl_out["t_imp"]["masked_by_oracle"] is True

    # CLI `controls --strict-empirical` exits 2 with clear error message
    rc_strict = cli_main(["--root", str(ws.root), "--provider", provider_name, "controls", "--strict-empirical"])
    assert rc_strict == 2
    assert "js <= 0.25" in capsys.readouterr().err

    # Strict task spec fails ws.validate() immediately
    t_strict = _task(
        "t_imp",
        thresholds=[MetricBound("js", "<=", 0.25)],
        empirical_baseline=EmpiricalBaselineSpec(name="train_vs_val_js", metrics={"js": 0.497}, strict=True),
    )
    ws.register_task(t_strict)
    with pytest.raises(ValueError, match="empirical train-split sanity control failed"):
        ws.validate()

    # Semantic RNG isolation check: control mutating non-eval stream raises RuntimeError
    @reg.empirical_baseline("t_imp")
    def _leaky_emp(task, streams):
        import torch

        torch.rand(1, generator=streams.generator("noise"))
        return {"js": 0.1}

    with pytest.raises(RuntimeError, match="mutated non-eval RNG stream"):
        ws.validate_controls(["t_imp"], strict_empirical=False)

    # 3. Adapter-level control registration with task-level override + static-only empirical baseline
    reg2 = ForgeRegistry()
    reg2.adapter("shared_adapter")(_ok_adapter(1.0))

    @reg2.control("shared_adapter", "oracle")
    def _shared_oracle(task):
        return {"js": 0.0}

    @reg2.empirical_baseline("shared_adapter", name="adapter_train_split")
    def _shared_emp(task):
        return {"js": 0.10}

    @reg2.empirical_baseline("t_override", name="task_train_split")
    def _override_emp(task):
        return {"js": 0.40}

    ws2 = ForgeWorkspace(tmp_path / "override", registry=reg2)
    ws2.register_task(_task("t_shared", adapter="shared_adapter", thresholds=[MetricBound("js", "<=", 0.25)]))
    ws2.register_task(_task("t_override", adapter="shared_adapter", thresholds=[MetricBound("js", "<=", 0.25)]))
    ws2.register_task(
        _task(
            "t_static_only",
            adapter="unhooked",
            thresholds=[MetricBound("js", "<=", 0.25)],
            empirical_baseline=EmpiricalBaselineSpec(name="static_train_floor", metrics={"js": 0.45}),
        )
    )
    ws2.register_task(_task("t_none", adapter="unhooked", thresholds=[MetricBound("js", "<=", 0.25)]))

    ctrl2 = ws2.validate_controls(strict_empirical=False)
    assert ctrl2["t_shared"]["status"] == "PASS"
    assert ctrl2["t_shared"]["empirical_baseline"]["baseline_name"] == "adapter_train_split"
    assert ctrl2["t_override"]["status"] == "WARN"
    assert ctrl2["t_override"]["masked_by_oracle"] is True
    assert ctrl2["t_override"]["empirical_baseline"]["baseline_name"] == "task_train_split"
    assert ctrl2["t_static_only"]["status"] == "WARN"
    assert ctrl2["t_static_only"]["empirical_baseline"]["status"] == "FAIL"
    assert ctrl2["t_none"]["status"] == "UNMEASURED"
