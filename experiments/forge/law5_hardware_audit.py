"""Inspect archived physical measurements for the two Law 5 questions without training."""
import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from .contracts import stable_hash

ROOT = Path(__file__).resolve().parents[2]
FRONTIER = "fl_law5_energy_action_frontier"
R256 = "dcgan_performance_r256"
R256_SPEC = {"image_size": 256, "batch_size": 16, "latent_dim": 128, "n_particles": 256,
             "base_channels": 64, "max_channels": 512}


# Resolved from the pre-existing Git objects so shallow checkouts reproduce the same audit.
PHASE2_COMMITS = {
    sha[:9]: sha for sha in (
        "238a617897aaa628b72b123e0648faee39117278", "66d5bfab7354b18b37549b8d85b2b020e8602396",
        "87d72c39b9f79c2d9702897c2d7d693afb2a236d", "c0a08e005628cd4e3fd4c8bbf17e6fd1249ced8d",
        "dc941984ce8399926015cc99f2814800a547b60e", "e4010a035832194aea0b90bf54ab5f82179fb232",
        "f396e5c6438d0dc3ab42de6fc9e472eec542d3ef", "f432dbce03667e4fcb2b9738a6ef8cdcdff1e261",
    )
}


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def frontier_measurement(result, task):
    """Check physical eligibility separately from the preserved scientific grade."""
    cost = result.get("cost") or {}
    e = cost.get("energy") or {}
    gpu, step = e.get("gpu_name"), e.get("sustained_pass_step")
    evaluation = task["evaluation"]
    steps = task["execution"]["steps"]
    required = evaluation["minimum_stable_checks"]
    count = evaluation["observations"]
    schedule = [math.ceil(i * steps / count) for i in range(1, count + 1)]
    ceiling = evaluation["energy_gate_profiles"].get(gpu, {}).get("max_joules_to_sustained_pass")
    final = result.get("evaluator_summary") or {}
    quality = (result.get("gate_status") == "PASS" and final.get("passed") is True
               and cost.get("completed_steps") == steps and (result.get("metrics") or {}).get("step") == steps
               and final.get("minimum_stable_checks") == required and final.get("terminal_passed") == required)
    reasons = []
    if not _positive(ceiling) or e.get("contended") is not False or not _positive(e.get("idle_power_watts")):
        reasons.append("missing uncontended hardware profile or idle baseline")
    if not quality:
        reasons.append("terminal quality or update budget not confirmed")
    first = e.get("first_pass_step")
    checkpoints = e.get("checkpoint_joules") or {}
    readings = [checkpoints.get(str(t)) for t in schedule]
    joules = checkpoints.get(str(step))
    if (step not in schedule or first not in schedule or schedule.index(step) - schedule.index(first) < required - 1
            or not all(_positive(j) for j in readings) or readings != sorted(readings)
            or e.get("energy_backend") != "nvml_energy_counter"
            or not _positive(joules) or e.get("cumulative_joules_to_sustained_pass") != joules
            or e.get("joules_to_sustained_pass") != joules):
        reasons.append("missing sustained-checkpoint counter reading")
        joules = None
    return {"gpu": gpu, "base_grade": result.get("gate_status"), "sustained_step": step,
            "whole_task_joules_at_sustained_step": joules, "idle_watts": e.get("idle_power_watts"),
            "action_ceiling_joules": ceiling, "action_blockers": reasons,
            "action_ceiling_verdict": None if reasons else ("PASS" if joules <= ceiling else "FAIL"),
            "reported_conv64_joules_per_update": (result.get("metrics") or {}).get("conv_joules_per_step")}


def r256_measurement(doc, candidate, arm):
    """Require one identifiable timing window with internally consistent physical units."""
    profile = arm.get("dcgan_r256") or {}
    m = profile.get("sustained_uninstrumented") or {}
    gpu = profile.get("gpu_name")
    source = arm.get("source_commit") or doc.get("source_commit")
    source = PHASE2_COMMITS.get(source, source)
    runtime = doc.get("torch_version") or doc.get("pytorch_version")
    joules, n = m.get("nvml_energy_total_joules"), m.get("measured_steps")
    j_step, idle, wall = m.get("joules_per_step"), m.get("idle_power_watts"), m.get("wall_seconds")
    dyn = m.get("dynamic_joules_per_step")
    ms = (m.get("step_ms") or {}).get("median")
    peak = m.get("peak_allocated_mib")
    blockers = []
    if not isinstance(source, str) or not re.fullmatch("[0-9a-f]{40}", source) or not runtime:
        blockers.append("incomplete executed source or PyTorch version")
    if (not gpu or arm.get("contended") is not False or profile.get("gpu_util_before") != [0, 0]
            or (doc.get("gpu_name") and doc["gpu_name"] != gpu)):
        blockers.append("unverified GPU cohort or contention")
    if (profile.get("task_id") != R256 or profile.get("spec") != R256_SPEC
            or profile.get("idea_id") != candidate or m.get("warmup_steps") != 5 or n != 50):
        blockers.append("different task, endpoint, or window")
    if not all(_positive(v) for v in (joules, j_step, idle, wall, ms, peak, n)):
        blockers.append("missing measured timing, peak memory, counter or baseline")
    elif (not math.isclose(j_step, joules / n) or type(dyn) not in (int, float)
          or not math.isclose(dyn, max(0., joules - idle * wall) / n)):
        blockers.append("energy arithmetic disagrees with measured window")
    return {"candidate": candidate, "source": source, "gpu": gpu, "pytorch": runtime,
            "total_j_per_step": j_step, "dynamic_j_per_step": dyn, "idle_watts": idle,
            "median_step_ms": ms, "peak_allocated_mib": peak, "blockers": blockers}


def audit(root=ROOT):
    root = Path(root)
    reports = root / "reports/forge"
    task_path = root / f"configs/forge/tasks/{FRONTIER}.json"
    task = json.loads(task_path.read_bytes())
    inputs = {}

    def bind(path, payload):
        rel = path.relative_to(root).as_posix()
        inputs[rel] = hashlib.sha256(payload).hexdigest()
        return rel

    bind(task_path, task_path.read_bytes())
    frontier = {}
    for directory, pattern in (("records", "readout-*.json"), ("technique-receipts", "*.json")):
        for path in sorted((reports / directory).glob(pattern)):
            raw = path.read_bytes()
            if FRONTIER.encode() not in raw:
                continue
            doc = json.loads(raw)
            for result in doc.get("task_results", []):
                if result.get("task_id") != FRONTIER:
                    continue
                source = bind(path, raw)
                # Multiple views can publish one actual observation unchanged.
                key = stable_hash([doc["candidate_revision"], result["compatibility_key"],
                                   result["gate_status"], result["metrics"], result["cost"]])
                if key not in frontier:
                    frontier[key] = {"candidate": doc["candidate_id"], "candidate_revision": doc["candidate_revision"],
                                     "compatibility_key": result["compatibility_key"], "publications": [],
                                     **frontier_measurement(result, task)}
                frontier[key]["publications"].append(source)
    steps, groups, projections = [], defaultdict(list), []
    for path in sorted((reports / "studies").glob("*energy-benchmark.json")):
        raw = path.read_bytes()
        doc = json.loads(raw)
        source = bind(path, raw)
        for candidate, arm in sorted(doc["energy_benchmark"].items()):
            entry = {"publication": source, **r256_measurement(doc, candidate, arm)}
            steps.append(entry)
            if not entry["blockers"]:
                # Keep publication boundaries even when two documents report the same GPU.
                groups[(source, entry["source"], entry["gpu"], entry["pytorch"])].append(candidate)
            for name in ("grid100", "ring16_acquisition", "grid100_mlp16", "staggered100"):
                run = arm.get(name) or {}
                estimate = run.get("joules_to_sustained_pass")
                if estimate is None:
                    continue
                avg, when = run.get("joules_per_step"), run.get("first_sustained_5check_step")
                projections.append({"publication": source, "candidate": candidate, "task": name,
                                    "equals_mean_times_step": _positive(avg) and _positive(when)
                                    and _positive(estimate) and math.isclose(estimate, avg * when),
                                    "checkpoint_counter_supplied": bool(run.get("checkpoint_joules"))})
    return {"source_files_sha256": inputs, "frontier": list(frontier.values()),
            "r256_measurements": steps, "r256_comparisons": [
                {"publication": p, "source": s, "gpu": g, "pytorch": r, "candidates": ids}
                for (p, s, g, r), ids in groups.items() if len(ids) > 1],
            "profiler_quality_estimates": projections}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print(json.dumps(audit(parser.parse_args().root), indent=2, sort_keys=True, allow_nan=False))
