"""Frozen public optimizer-component study and independent resource grader."""
from __future__ import annotations

import pickle
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from benchmarks.toy_audit import cpu_update_overhead as probe

from .api import task_formulation_context
from .contracts import file_hash, stable_hash
from .sampling import PARAMETER_MEASUREMENT, executed_receipt
from .state import state_digest

TASK = "cpu_update_overhead"
HOST = {"component": "Recipe.make_generator_optimizer", "width": probe.WIDTH, "batch": probe.WIDTH,
        "objective": "Gaussian cyclic linear regression", "warmup": probe.WARMUP, "block": probe.BLOCK,
        "population_mse_ratio_eligibility": .9, "cpu_dtype": "float32"}
SOURCES = ("benchmarks/toy_audit/cpu_update_overhead.py", "experiments/forge/cpu_update_overhead.py")
THRESHOLDS = [[key, "<=", value] for key, value in probe.LIMITS.items()]
GUARDS = {"finite_state": True, "optimizer_roles": ["generator"], "exact_optimizer_updates": True}
RESOURCES = {"cpu_threads": 1, "gpus": 0, "gpu_memory_mb": 0, "timeout_seconds": 120, "allow_cpu": True}
EX = {"initializer": "deterministic_orthogonal", "host": TASK, "steps": probe.CHECKS[-1],
      "resources": {"batch_size": probe.WIDTH}, "original_schedule_horizon": 7000, "protocol": "screening", "prior_contract": "recipe_owned_v1",
      "prior_applicability": "not_sampled", "prior": {"kind": "mog", "sigma": .025, "standardize": False},
      "execution_path": "public_components", "produces_state": False, "host_source": SOURCES[0], "host_definition": HOST}
EV = {"kind": TASK, "sampling_contract_version": 1, "sampling_law": PARAMETER_MEASUREMENT,
      "eval_output_noise": "not_applied_to_measurement", "scoring_weights": "live", "observations": len(probe.CHECKS),
      "minimum_stable_checks": len(probe.CHECKS), "guards": GUARDS, "thresholds": THRESHOLDS}


def validate_task(task):
    if (task.get("id") != TASK or task.get("adapter") != TASK or task.get("resources") != RESOURCES
            or any(task["execution"].get(k) != v for k, v in EX.items())
            or any(task["evaluation"].get(k) != v for k, v in EV.items())
            or set(task["evaluation"].get("sources", {})) != set(SOURCES)):
        raise ValueError("task differs from frozen CPU component, workload, eligibility or resource budget")


def context(task, candidate, root=None):
    ctx = task_formulation_context(candidate, task, {"seed": 0}, device="cpu", root=root)
    if (ctx.recipe.optimizer_family != "adam" or ctx.recipe.constraint_geometry_mode != "none"
            or ctx.recipe.adam_variant != "pytorch" or ctx.recipe.prior_proximal_strength != 0):
        raise ValueError("this component profile supports the plain public PyTorch Adam generator optimizer")
    return ctx


def preflight(task, candidate, *, root=None):
    try:
        validate_task(task)
        context(task, candidate, root)
    except (TypeError, ValueError, KeyError) as error:
        return [str(error)]
    return []


def run(request, task, output, device):
    validate_task(task)
    if request["protocol"]["seed"] != 0 or str(device) != "cpu" or torch.get_num_threads() != 1:
        raise ValueError("CPU component profile requires protocol seed 0 and one CPU thread")
    ctx = context(task, request["candidate"])
    start = time.monotonic()
    evidence = probe.execute(ctx.recipe, Path(output))
    evidence.update(executed_receipt(PARAMETER_MEASUREMENT, eval_output_noise="not_applied_to_measurement"))
    evidence.update(scoring_weights="live", executed_scoring_weights="live",
                    recipe_hash=stable_hash(ctx.recipe.to_dict()), optimizer_class="torch.optim.Adam",
                    guards={"all_finite": True, "optimizer_updates": {"generator": probe.CHECKS[-1]}})
    return {"evidence": evidence, "applied": ctx.receipt(), "execution_path": ctx.execution_path,
            "cost": {"completed_steps": probe.CHECKS[-1], "adapter_loop_seconds": time.monotonic() - start}}


def grade(task, evidence, applied, candidate, directory, witnessed):
    try:
        validate_task(task)
        if not candidate or not directory or not evidence.get("artifact_hashes"):
            return "INCOMPLETE", "the frozen candidate, evaluator-owned attempt directory and artifacts are required"
        if not isinstance(witnessed, dict) or not witnessed:
            return "INCOMPLETE", "the worker CPU execution observation is required"
        recipe = context(task, candidate).recipe
        if (applied["execution_path"] != "public_components" or stable_hash(applied["recipe"]) != stable_hash(recipe.to_dict())
                or evidence["recipe_hash"] != stable_hash(recipe.to_dict())
                or evidence["optimizer_class"] != "torch.optim.Adam" or evidence["executed_scoring_weights"] != "live"
                or evidence["runtime"]["threads"] != 1 or evidence["runtime"]["device"] != "cpu"
                or stable_hash(witnessed["resolved_recipe"]) != stable_hash(applied["recipe"])
                or witnessed["compute"]["backend"] != "cpu" or witnessed["compute"]["threads"] != 1
                or witnessed["compute"]["model"] != evidence["runtime"]["cpu"]
                or witnessed["runtime"]["packages"]["torch"].split("+")[0] != evidence["runtime"]["torch"].split("+")[0]
                or witnessed["execution"]["execution_path"] != "public_components" or witnessed["protocol"]["seed"] != 0
                or witnessed["sampling"]["scoring_weights"] != "live"
                or witnessed["sampling"]["sampling_law"] != PARAMETER_MEASUREMENT
                or witnessed["sampling"]["eval_output_noise"] != "not_applied_to_measurement"):
            return "INVALID", "candidate, optimizer, CPU or executed live-weight contract differs"
        path = Path(directory)
        labels = [f"{s}-actual" for s in probe.CHECKS] + ["28-" + c for c in probe.CONTROLS]
        files = {label + ".json" for label in labels} | {"measurement.pt", "goal.gif"}
        if files - evidence["artifact_hashes"].keys() or any(not (path / f).is_file() for f in files):
            return "INCOMPLETE", "all measured profiles, checkpoint and training GIF required"
        if any(file_hash(path / f) != evidence["artifact_hashes"][f] for f in files):
            return "INVALID", "artifact digest differs from measured files"
        saved = torch.load(path / "measurement.pt", map_location="cpu", weights_only=True)
        replay = probe.observe(recipe)
        for name in ("initial_hash", "initial_error", "checkpoints", "terminal", "summaries"):
            if state_digest(replay[name]) != state_digest(saved[name]):
                return "INVALID", f"independent public optimizer trajectory differs at {name}"
        if evidence["initial_error"] != replay["initial_error"] or saved["profiles"] != evidence["profiles"]:
            return "INVALID", "worker summary differs from saved measurement"
        for label in labels:
            actual = probe.parse_trace(path / (label + ".json"))
            if any(actual[k] != saved["profiles"][label][k] for k in actual):
                return "INVALID", "reported dense work or allocator peak differs from the actual trace"
        # Replicate the nested-storage observation in a fresh optimizer. Allocation of
        # this persistent buffer precedes the timed region and its trace alone cannot show it.
        with TemporaryDirectory() as temporary:
            repeated = probe.profile_step(recipe, replay["checkpoints"][probe.CHECKS[-1]],
                                          Path(temporary) / "nested.json", "nested")
        if repeated != saved["profiles"]["28-nested"]:
            return "INVALID", "nested-state control differs from an independently profiled public optimizer"
        probe.verify_profiles(saved, saved["profiles"])
        obs = probe.metrics(saved, saved["profiles"])
        if obs != evidence["observations"] or obs[-1] != evidence["live"]:
            return "INVALID", "resource observations differ from timings, physical trace or replayed state"
        if obs[-1]["population_mse"] > .9 * saved["initial_error"]:
            return "BLOCKED", "trajectory missed the declared population progress prerequisite for resource comparison"
    except (KeyError, FileNotFoundError) as error:
        return "INCOMPLETE", str(error)
    except (ValueError, TypeError, AttributeError, IndexError, RuntimeError, EOFError, OSError, pickle.UnpicklingError) as error:
        return "INVALID", str(error)
    return None
