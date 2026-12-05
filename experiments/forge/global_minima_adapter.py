"""Forge adapter and fail-closed contract validation for Global-Minima GAN stretch tasks."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from pathlib import Path
from typing import Any

import torch

from particlegan import unwrap_prior

from .api import CapabilityError, task_formulation_context
from .contracts import file_hash
from .priors import prior_noise_sigma, recipe_owned_prior
from .sampling import PUBLIC_PRIOR_CLEAN
from .state import state_digest

ADAPTER = "global_minima"
GLOBAL_MINIMA_KINDS = frozenset({
    "global_minima_algebraic_net",
    "global_minima_lp_polytope",
})

_VERIFIED_ORACLES: dict[str, bool] = {}


def _spec_and_thresholds(kind: str) -> tuple[dict[str, Any], list[list[Any]]]:
    from benchmarks.toy_audit import api_global_minima as provider

    if kind not in provider.SPECS or kind not in provider.THRESHOLDS:
        raise ValueError(f"global_minima provider missing spec or thresholds for {kind!r}")
    return deepcopy(provider.SPECS[kind]), deepcopy(provider.THRESHOLDS[kind])


def _verify_oracle_controls() -> None:
    from benchmarks.toy_audit import api_global_minima as provider

    mod_file = getattr(provider, "__file__", None)
    digest = file_hash(Path(mod_file)) if mod_file and Path(mod_file).is_file() else "memory"
    if _VERIFIED_ORACLES.get(digest):
        return
    controls = provider.oracle_controls()
    if not isinstance(controls, dict) or not controls:
        raise ValueError("global_minima provider returned empty oracle_controls")
    for name, control in controls.items():
        if not isinstance(control, dict) or control.get("passed") is not control.get("expected_pass"):
            raise ValueError(f"global_minima scorer oracle control failed: {name}")
    _VERIFIED_ORACLES[digest] = True


def _contract_payload(kind: str, spec: dict[str, Any]) -> dict[str, Any]:
    res = spec["resources"]
    prior = spec["prior"]
    model = spec["model"]
    return {
        "schema_version": 1,
        "kind": kind,
        "adapter": ADAPTER,
        "execution_path": str(spec["execution_path"]),
        "prior_kind": str(prior["kind"]),
        "prior_sigma": float(prior["sigma"]),
        "standardize": bool(prior["standardize"]),
        "num_particles": int(res["num_particles"]),
        "z_dim": int(res["z_dim"]),
        "batch_size": int(res["batch_size"]),
        "model_family": str(model["family"]),
        "sampling_law": str(spec["sampling_law"]),
    }


def _validate_prior_block(kind: str, execution: dict[str, Any], expected_prior: dict[str, Any]) -> None:
    prior = execution.get("prior")
    if (
        not isinstance(prior, dict)
        or prior.get("kind") != expected_prior["kind"]
        or float(prior.get("sigma", -1.0)) != float(expected_prior["sigma"])
        or prior.get("standardize") is not expected_prior["standardize"]
        or "learnable" in prior
    ):
        raise ValueError(f"global_minima task {kind} prior differs from its frozen specification")


def _validate_eval_block(
    kind: str,
    evaluation: dict[str, Any],
    expected_spec: dict[str, Any],
    expected_thresholds: list[list[Any]],
    *,
    is_prefix: bool,
) -> None:
    if evaluation.get("thresholds") != expected_thresholds:
        raise ValueError("global_minima evaluation.thresholds differ from the frozen scorer")
    expected_min_stable = int(expected_spec.get("minimum_stable_checks", 5))
    min_stable = evaluation.get("minimum_stable_checks")
    if type(min_stable) is not int or (not is_prefix and min_stable != expected_min_stable) or min_stable < 1:
        raise ValueError(f"global_minima task {kind} requires minimum_stable_checks == {expected_min_stable}")
    expected_obs = int(expected_spec.get("observations", 24))
    obs_count = evaluation.get("observations", expected_obs)
    if type(obs_count) is not int or obs_count < 1 or (not is_prefix and obs_count != expected_obs):
        raise ValueError(f"global_minima task {kind} requires {expected_obs} scheduled observations")
    expected_eval = int(expected_spec["eval_samples"])
    eval_samples = evaluation.get("eval_samples", expected_eval)
    if type(eval_samples) is not int or eval_samples < 16 or (not is_prefix and eval_samples != expected_eval):
        raise ValueError(f"global_minima task {kind} requires eval_samples == {expected_eval}")
    if evaluation.get("scoring_weights", "live") != "live":
        raise ValueError("global_minima tasks score live unaveraged weights")
    if evaluation.get("sampling_law") != expected_spec["sampling_law"]:
        raise ValueError("global_minima evaluation.sampling_law differs from frozen specification")


def _validate_host_spec(
    execution: dict[str, Any],
    expected_spec: dict[str, Any],
    *,
    is_prefix: bool,
) -> None:
    actual_spec = execution.get("host_definition")
    if not isinstance(actual_spec, dict):
        raise TypeError("global_minima execution.host_definition must be an object")
    steps = execution.get("steps")
    if type(steps) is not int or steps < 1:
        raise ValueError("global_minima execution.steps must be a positive integer")
    if is_prefix:
        expected_cmp = deepcopy(expected_spec)
        for field in ("steps", "eval_samples", "observations", "minimum_stable_checks"):
            if field in actual_spec:
                expected_cmp[field] = actual_spec[field]
        if actual_spec != expected_cmp:
            raise ValueError("global_minima host_definition differs from the frozen task specification")
    elif actual_spec != expected_spec or steps != int(expected_spec["steps"]):
        raise ValueError("global_minima host_definition or step budget differs from the frozen specification")


def _validate_sources(evaluation: dict[str, Any], root: Path | None) -> None:
    if root is None:
        return
    for rel_path, expected_sha in evaluation.get("sources", {}).items():
        if file_hash(Path(root) / rel_path) != expected_sha:
            raise ValueError(f"global_minima source binding differs: {rel_path}")


def validate_task(
    task: dict[str, Any],
    *,
    root: Path | None = None,
    allow_software_prefix: bool = False,
) -> dict[str, Any]:
    if not isinstance(task, dict) or task.get("adapter") != ADAPTER:
        raise ValueError(f"global_minima validator requires adapter == {ADAPTER!r}")
    execution = task.get("execution")
    evaluation = task.get("evaluation")
    if not isinstance(execution, dict) or not isinstance(evaluation, dict):
        raise TypeError("global_minima task requires execution and evaluation objects")

    kind = evaluation.get("kind")
    if not isinstance(kind, str) or kind not in GLOBAL_MINIMA_KINDS:
        raise ValueError(f"unsupported global_minima evaluation.kind: {kind!r}")
    if execution.get("host") != kind:
        raise ValueError("global_minima execution.host must match evaluation.kind")

    expected_spec, expected_thresholds = _spec_and_thresholds(kind)
    is_prefix = allow_software_prefix and str(task.get("id", "")).endswith("-software-prefix")
    _validate_host_spec(execution, expected_spec, is_prefix=is_prefix)
    if not recipe_owned_prior(task):
        raise ValueError("global_minima tasks require prior_contract='recipe_owned_v1'")
    _validate_prior_block(kind, execution, expected_spec["prior"])
    _validate_eval_block(kind, evaluation, expected_spec, expected_thresholds, is_prefix=is_prefix)
    _validate_sources(evaluation, root)
    _verify_oracle_controls()
    return expected_spec


def global_minima_context(
    request: dict[str, Any],
    task: dict[str, Any],
    device: str,
    *,
    root: Path | None = None,
    allow_software_prefix: bool = False,
):
    spec = validate_task(task, root=root, allow_software_prefix=allow_software_prefix)
    context = task_formulation_context(
        request["candidate"], task, request.get("protocol"), device=device, root=root
    )
    if context.initializer != "deterministic_orthogonal":
        raise CapabilityError(["global_minima requires named deterministic_orthogonal initialization"])
    if context.recipe.prior_code_law != "table":
        raise CapabilityError(["global_minima requires Recipe.prior_code_law == 'table'"])
    expected_prior = spec["prior"]
    expected_sigma = float(expected_prior["sigma"])
    raw_sigma = context.prior_config.get("sigma")
    effective_sigma = prior_noise_sigma(context.prior_config)
    if (
        context.prior_config.get("kind") != expected_prior["kind"]
        or raw_sigma is None
        or isinstance(raw_sigma, bool)
        or not math.isfinite(float(raw_sigma))
        or not math.isclose(float(raw_sigma), expected_sigma, rel_tol=0.0, abs_tol=1e-12)
        or not math.isclose(float(effective_sigma), expected_sigma, rel_tol=0.0, abs_tol=1e-12)
        or bool(context.prior_config.get("standardize")) is not bool(expected_prior["standardize"])
    ):
        raise CapabilityError([
            f"global_minima task {spec['kind']} requires effective "
            f"{expected_prior['kind']}(sigma={expected_sigma}, standardize={expected_prior['standardize']})"
        ])
    return context


def preflight(task: dict[str, Any], candidate: dict[str, Any], *, root: Path | None = None) -> list[str]:
    try:
        global_minima_context(
            {"candidate": candidate, "protocol": {"seed": 0}},
            task,
            "cpu",
            root=root,
            allow_software_prefix=str(task.get("id", "")).endswith("-software-prefix"),
        )
    except CapabilityError as error:
        return list(error.blockers)
    except (ValueError, KeyError, TypeError, OSError) as error:
        return [str(error)]
    return []


def grade(task: dict[str, Any], evidence: dict[str, Any]) -> tuple[str, str] | None:
    try:
        spec = validate_task(task)
    except (ValueError, TypeError, KeyError) as error:
        return "INVALID", str(error)

    kind = task["evaluation"]["kind"]
    expected_contract = _contract_payload(kind, spec)
    observed = evidence.get("global_minima_contract")
    if not isinstance(observed, dict):
        return "INCOMPLETE", "missing observed global_minima execution contract"
    if observed != expected_contract:
        return "INVALID", "observed global_minima contract differs from the frozen task"

    gif = evidence.get("actual_training_gif")
    if not isinstance(gif, dict) or not isinstance(gif.get("sha256"), str) or not gif["sha256"]:
        return "INCOMPLETE", "missing actual-training GIF"

    steps = int(task["execution"]["steps"])
    count = int(task["evaluation"].get("observations", spec.get("observations", 24)))
    expected_steps = sorted({math.ceil(i * steps / count) for i in range(1, count + 1)})
    points = evidence.get("observations")
    if not isinstance(points, list) or [pt.get("step") for pt in points if isinstance(pt, dict)] != expected_steps:
        return "INCOMPLETE", f"all {len(expected_steps)} declared global_minima checkpoints are required"
    live = evidence.get("live")
    if not isinstance(live, dict) or live.get("step") != steps:
        return "INCOMPLETE", "final live metrics at the complete update budget are required"
    return None


def _render_training_gif(task: dict[str, Any], frames: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    from benchmarks.toy_audit.api_run import render_gif

    steps = int(task["execution"]["steps"])
    min_stable = int(task["evaluation"].get("minimum_stable_checks", 5))
    obs_target = int(task["evaluation"].get("observations", 24))
    passed = (
        len(frames) == obs_target
        and len(frames) >= min_stable
        and all(frame["passed"] for frame in frames[-min_stable:])
    )
    path = Path(output_dir) / "goal.gif"
    render_gif(
        {
            "id": task["id"],
            "goal": task.get("description") or task["execution"]["host_definition"]["target"],
            "default_steps": steps,
        },
        frames,
        path,
        full_budget=(len(frames) == obs_target),
        requested_steps=steps,
        final_verdict="PASS" if passed else "FAIL",
    )
    return {"path": str(path.resolve()), "sha256": file_hash(path), "frames": len(frames)}


def run(request: dict[str, Any], task: dict[str, Any], output_dir: Path, device: str) -> dict[str, Any]:
    from benchmarks.toy_audit.api_global_minima import (
        build_models_for_spec,
        sample_target_for_kind,
        score_for_kind,
    )
    from .adapters import _checkpoints, _event, _host_receipt, _Run

    allow_prefix = str(task.get("id", "")).endswith("-software-prefix")
    context = global_minima_context(request, task, device, allow_software_prefix=allow_prefix)
    kind = task["evaluation"]["kind"]
    spec = task["execution"]["host_definition"]
    steps = int(task["execution"]["steps"])
    eval_samples = int(task["evaluation"].get("eval_samples", spec["eval_samples"]))

    def _make_g():
        g_mod, _ = build_models_for_spec(spec, z_dim=context.recipe.z_dim)
        return g_mod

    def _make_d():
        _, d_mod = build_models_for_spec(spec, z_dim=context.recipe.z_dim)
        return d_mod

    g = context.construct(_make_g, component="generator").to(context.device)
    d = context.construct(_make_d, component="discriminator").to(context.device)
    trainer = context.build_trainer(g, d, max_steps=steps)
    initial_params = {
        role: state_digest(dict(model.named_parameters()))
        for role, model in (("generator", g), ("discriminator", d), ("prior", unwrap_prior(trainer.prior)))
    }
    host_receipt = _host_receipt(spec, None, g, d)

    runner = _Run(context, trainer, output_dir, task, sampling_law=PUBLIC_PRIOR_CLEAN)
    data_rng = context.streams.generator("data", component="target", purpose="training", device="cpu")
    checkpoints = set(_checkpoints(task))
    observations: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    batch_digest = hashlib.sha256()

    def _observe(current_step: int) -> dict[str, Any]:
        eval_stream = context.streams.generator("eval", component="live", purpose="samples")
        samples = trainer.sample(
            eval_samples,
            output_noise=False,
            generator=eval_stream,
        )
        scored = score_for_kind(kind, samples)
        frames.append(
            {
                "step": current_step,
                "passed": scored["passed"],
                "failed_bounds": list(scored["failed_bounds"]),
                "metrics": dict(scored["metrics"]),
                "views": scored["views"],
            }
        )
        return dict(scored["metrics"])

    for step in range(1, steps + 1):
        batch_cpu = sample_target_for_kind(kind, context.recipe.batch_size, data_rng, device="cpu")
        batch_digest.update(batch_cpu.numpy().tobytes())
        runner.step(batch_cpu.to(context.device))
        if step in checkpoints:
            row = runner.evaluate(lambda s=step: _observe(s))
            observations.append({"step": step, **row})
            _event("observation", task=task["id"], step=step, metrics=row)

    gif_receipt = _render_training_gif(task, frames, Path(output_dir))
    evidence = {
        "observations": observations,
        "live": observations[-1],
        "host": host_receipt,
        "initial_parameters": initial_params,
        "batch_sequence_sha256": batch_digest.hexdigest(),
        "global_minima_contract": _contract_payload(kind, spec),
        "actual_training_gif": gif_receipt,
    }
    return runner.receipt(evidence, save_state=task["execution"].get("produces_state", False))
