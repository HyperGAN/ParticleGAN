"""Forge adapter and fail-closed contract validation for Provisional Law 5 probes."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import time
from typing import Any

import torch

from particlegan import unwrap_prior

from .api import CapabilityError, task_formulation_context
from .artifacts import save_provenance_checkpoint
from .contracts import atomic_json, file_hash
from .priors import prior_noise_sigma, prior_policy_receipt, recipe_owned_prior
from .sampling import PUBLIC_PRIOR_CLEAN, executed_receipt
from .state import state_digest
from .telemetry import PhaseTimer

LAW5_KINDS = frozenset({
    "fl_law5a_masked_obs_recovery",
    "fl_law5b_intrinsic_subspace_d64",
})

_VERIFIED_ORACLES: dict[str, bool] = {}


def _spec_and_thresholds(kind: str) -> tuple[dict[str, Any], list[list[Any]]]:
    from benchmarks.toy_audit import api_law5

    if kind not in api_law5.SPECS or kind not in api_law5.THRESHOLDS:
        raise ValueError(f"law5_probe provider missing spec or thresholds for {kind!r}")
    return deepcopy(api_law5.SPECS[kind]), deepcopy(api_law5.THRESHOLDS[kind])


def _verify_oracle_controls() -> None:
    from benchmarks.toy_audit import api_law5

    mod_file = getattr(api_law5, "__file__", None)
    digest = file_hash(Path(mod_file)) if mod_file and Path(mod_file).is_file() else "memory"
    if _VERIFIED_ORACLES.get(digest):
        return
    controls = api_law5.oracle_controls()
    if not isinstance(controls, dict) or not controls:
        raise ValueError("law5_probe provider returned empty oracle_controls")
    for name, control in controls.items():
        if not isinstance(control, dict) or control.get("passed") is not control.get("expected_pass"):
            raise ValueError(f"law5_probe scorer oracle control failed: {name}")
    _VERIFIED_ORACLES[digest] = True


def _contract_payload(kind: str, spec: dict[str, Any]) -> dict[str, Any]:
    res = spec["resources"]
    prior = spec["prior"]
    return {
        "schema_version": 1,
        "kind": kind,
        "law": str(spec["law"]),
        "execution_path": str(spec["execution_path"]),
        "prior_kind": str(prior["kind"]),
        "prior_sigma": float(prior["sigma"]),
        "num_particles": int(res["num_particles"]),
        "z_dim": int(res["z_dim"]),
        "batch_size": int(res["batch_size"]),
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
        raise ValueError(f"law5_probe task {kind} prior differs from its frozen specification")


def _validate_eval_block(
    kind: str,
    evaluation: dict[str, Any],
    expected_spec: dict[str, Any],
    expected_thresholds: list[list[Any]],
    *,
    is_prefix: bool,
) -> None:
    if evaluation.get("thresholds") != expected_thresholds:
        raise ValueError("law5_probe evaluation.thresholds differ from the frozen scorer")
    expected_min_stable = int(expected_spec.get("minimum_stable_checks", 5))
    min_stable = evaluation.get("minimum_stable_checks")
    if type(min_stable) is not int or min_stable != expected_min_stable:
        raise ValueError(f"law5_probe task {kind} requires minimum_stable_checks == {expected_min_stable}")
    expected_obs = int(expected_spec.get("observations", 24))
    obs_count = evaluation.get("observations", expected_obs)
    if type(obs_count) is not int or obs_count < 1 or (not is_prefix and obs_count != expected_obs):
        raise ValueError(f"law5_probe task {kind} requires {expected_obs} scheduled observations")
    expected_eval = int(expected_spec["eval_samples"])
    eval_samples = evaluation.get("eval_samples", expected_eval)
    if type(eval_samples) is not int or eval_samples < 1 or (not is_prefix and eval_samples != expected_eval):
        raise ValueError(f"law5_probe task {kind} requires eval_samples == {expected_eval}")
    if evaluation.get("scoring_weights", "live") != "live":
        raise ValueError("law5_probe tasks score live unaveraged weights")
    if evaluation.get("sampling_law") != expected_spec["sampling_law"]:
        raise ValueError("law5_probe evaluation.sampling_law differs from frozen specification")


def _validate_host_spec(
    execution: dict[str, Any],
    expected_spec: dict[str, Any],
    *,
    is_prefix: bool,
) -> None:
    actual_spec = execution.get("host_definition")
    if not isinstance(actual_spec, dict):
        raise TypeError("law5_probe execution.host_definition must be an object")
    steps = execution.get("steps")
    if type(steps) is not int or steps < 1:
        raise ValueError("law5_probe execution.steps must be a positive integer")
    if is_prefix:
        expected_cmp = {**expected_spec, "steps": actual_spec.get("steps", expected_spec["steps"])}
        if actual_spec != expected_cmp:
            raise ValueError("law5_probe host_definition differs from the frozen task specification")
    elif actual_spec != expected_spec or steps != int(expected_spec["steps"]):
        raise ValueError("law5_probe host_definition or step budget differs from the frozen specification")


def _validate_sources(evaluation: dict[str, Any], root: Path | None) -> None:
    if root is None:
        return
    for rel_path, expected_sha in evaluation.get("sources", {}).items():
        if file_hash(Path(root) / rel_path) != expected_sha:
            raise ValueError(f"law5_probe source binding differs: {rel_path}")


def validate_task(
    task: dict[str, Any],
    *,
    root: Path | None = None,
    allow_software_prefix: bool = False,
) -> dict[str, Any]:
    if not isinstance(task, dict) or task.get("adapter") != "law5_probe":
        raise ValueError("law5_probe validator requires adapter == 'law5_probe'")
    execution = task.get("execution")
    evaluation = task.get("evaluation")
    if not isinstance(execution, dict) or not isinstance(evaluation, dict):
        raise TypeError("law5_probe task requires execution and evaluation objects")

    kind = evaluation.get("kind")
    if not isinstance(kind, str) or kind not in LAW5_KINDS:
        raise ValueError(f"unsupported law5_probe evaluation.kind: {kind!r}")
    if execution.get("host") != kind:
        raise ValueError("law5_probe execution.host must match evaluation.kind")

    expected_spec, expected_thresholds = _spec_and_thresholds(kind)
    is_prefix = allow_software_prefix and str(task.get("id", "")).endswith("-software-prefix")
    _validate_host_spec(execution, expected_spec, is_prefix=is_prefix)
    if not recipe_owned_prior(task):
        raise ValueError("law5_probe tasks require prior_contract='recipe_owned_v1'")
    _validate_prior_block(kind, execution, expected_spec["prior"])
    _validate_eval_block(kind, evaluation, expected_spec, expected_thresholds, is_prefix=is_prefix)
    _validate_sources(evaluation, root)
    _verify_oracle_controls()
    return expected_spec


def law5_context(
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
        raise CapabilityError(["law5_probe requires named deterministic_orthogonal initialization"])
    if context.recipe.prior_code_law != "table":
        raise CapabilityError(["law5_probe requires Recipe.prior_code_law == 'table'"])
    expected_prior = spec["prior"]
    if (
        context.prior_config.get("kind") != expected_prior["kind"]
        or float(context.prior_config.get("sigma", -1.0)) != float(expected_prior["sigma"])
        or prior_noise_sigma(context.prior_config) != float(expected_prior["sigma"])
    ):
        raise CapabilityError([
            f"law5_probe task {spec['kind']} requires effective "
            f"{expected_prior['kind']}(sigma={expected_prior['sigma']})"
        ])
    if spec["execution_path"] == "public_components":
        if (
            context.recipe.model != "gan"
            or context.recipe.conditioning != "scalar"
            or context.recipe.encoder_mode != "none"
            or context.recipe.row_policy != "independent"
        ):
            raise CapabilityError([
                "law5_probe public_components requires model='gan', conditioning='scalar', "
                "encoder_mode='none', row_policy='independent'"
            ])
    return context


def preflight(task: dict[str, Any], candidate: dict[str, Any], *, root: Path | None = None) -> list[str]:
    try:
        law5_context(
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
    observed = evidence.get("law5_contract")
    if not isinstance(observed, dict):
        return "INCOMPLETE", "missing observed law5_probe execution contract"
    if observed != expected_contract:
        return "INVALID", "observed law5_probe contract differs from the frozen task"

    gif = evidence.get("actual_training_gif")
    if not isinstance(gif, dict) or not isinstance(gif.get("sha256"), str) or not gif["sha256"]:
        return "INCOMPLETE", "missing actual-training GIF"

    steps = int(task["execution"]["steps"])
    count = int(task["evaluation"].get("observations", spec.get("observations", 24)))
    expected_steps = sorted({math.ceil(i * steps / count) for i in range(1, count + 1)})
    points = evidence.get("observations")
    if not isinstance(points, list) or [pt.get("step") for pt in points if isinstance(pt, dict)] != expected_steps:
        return "INCOMPLETE", f"all {len(expected_steps)} declared law5_probe checkpoints are required"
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
            "goal": task.get("description") or task["execution"]["host_definition"]["goal"],
            "default_steps": steps,
        },
        frames,
        path,
        full_budget=(len(frames) == obs_target),
        requested_steps=steps,
        final_verdict="PASS" if passed else "FAIL",
    )
    return {"path": str(path.resolve()), "sha256": file_hash(path), "frames": len(frames)}


def _count_updates(optimizer, parameters) -> int:
    values = [
        int(optimizer.state[p]["step"])
        for p in parameters
        if p in optimizer.state and "step" in optimizer.state[p]
    ]
    return min(values) if values else 0


def _fixture_handles(fixture) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    trainer = getattr(fixture, "trainer", None)
    if trainer is not None:
        return (trainer.G, trainer.D, trainer.prior, trainer.opt_g, trainer.opt_d, trainer.penalty, trainer)
    return (fixture.G, fixture.D, fixture.prior, fixture.opt_g, fixture.opt_d, fixture.penalty, None)


def _audit_rng_boundary(
    context,
    before: dict[str, Any],
    global_before: torch.Tensor,
    cuda_before: torch.Tensor | None,
) -> dict[str, Any]:
    allowed = [
        key
        for key, binding in context.streams.manifest()["bindings"].items()
        if binding["family"] == "eval"
    ]
    rng_audit = context.streams.compare(before, context.streams.audit(), allowed=allowed)
    if not torch.equal(global_before, torch.get_rng_state()):
        rng_audit["unintended_rng_deviations"] += 1
        rng_audit["unintended_streams"].append("global_cpu")
    if cuda_before is not None and not torch.equal(cuda_before, torch.cuda.get_rng_state(context.device)):
        rng_audit["unintended_rng_deviations"] += 1
        rng_audit["unintended_streams"].append("global_cuda")
    return rng_audit


def run(request: dict[str, Any], task: dict[str, Any], output_dir: Path, device: str) -> dict[str, Any]:
    from benchmarks.toy_audit import api_contract, api_law5
    from .adapters import _checkpoints, _event, _finite_tree, _host_receipt
    from .mechanisms import MechanismAudit, mechanism_blockers
    from .optimizer_diagnostics import attach

    is_prefix = str(task.get("id", "")).endswith("-software-prefix")
    context = law5_context(request, task, device, allow_software_prefix=is_prefix)
    kind = task["evaluation"]["kind"]
    spec = task["execution"]["host_definition"]
    steps = int(task["execution"]["steps"])
    eval_samples = int(task["evaluation"].get("eval_samples", spec["eval_samples"]))
    seed = int((request.get("protocol") or {}).get("seed", 0))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    fixture = api_law5.build_case(kind, device=context.device, seed=seed, max_steps=steps, components=context)
    gen, disc, prior, opt_g, opt_d, penalty, trainer = _fixture_handles(fixture)
    if trainer is not None:
        orig_step = trainer.step

        def _audited_step(real, *, generator_real=None, collect_stats=False):
            del collect_stats
            return orig_step(real, generator_real=generator_real, collect_stats=True)

        trainer.step = _audited_step

    initial_params = {
        role: state_digest(dict(model.named_parameters()))
        for role, model in (("generator", gen), ("discriminator", disc), ("prior", unwrap_prior(prior)))
    }
    host = _host_receipt(spec, None, gen, disc)
    host["initial_prior_sha256"] = state_digest(prior.state_dict())

    checkpoints = set(_checkpoints(task))
    audit = MechanismAudit(context.recipe, opt_d, [opt_g])
    timing = PhaseTimer(
        synchronize=(lambda: torch.cuda.synchronize(context.device)) if context.device.type == "cuda" else None
    )
    optimizer_diagnostics = attach({"G": opt_g, "D": opt_d}, disc, output, checkpoints, prior=prior)

    observations: list[dict[str, Any]] = []
    observation_margins: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    rng_audits: list[dict[str, Any]] = []
    started = time.monotonic()
    finite = True

    for step in range(1, steps + 1):
        with timing.measure("training_updates"):
            update = fixture.step()
        finite = finite and _finite_tree(update)
        p_stats = (
            update.get("penalty_stats")
            if isinstance(update, dict) and isinstance(update.get("penalty_stats"), dict)
            else getattr(penalty, "last_stats", None)
        )
        audit.observe_penalty(p_stats or {})
        if not finite:
            raise FloatingPointError(f"nonfinite law5_probe public-API update on {kind}")
        if step not in checkpoints:
            continue

        before = context.streams.audit()
        global_before = torch.get_rng_state().clone()
        cuda_before = torch.cuda.get_rng_state(context.device).clone() if context.device.type == "cuda" else None
        with timing.measure("evaluation"):
            obs_seed = None if spec["execution_path"] == "public_components" else seed + 10000
            raw_observed = fixture.observe(n=eval_samples, seed=obs_seed)
            observed = api_contract.validate_observation(raw_observed)
        metrics = deepcopy(observed["metrics"])
        margins = deepcopy(raw_observed.get("margins", {}))
        finite = finite and _finite_tree(metrics) and _finite_tree(margins)
        rng_audits.append(_audit_rng_boundary(context, before, global_before, cuda_before))

        observations.append({"step": step, **metrics})
        observation_margins.append({
            "step": step,
            "margins": margins,
            "min_margin": raw_observed.get("min_margin", metrics.get("min_margin")),
        })
        frames.append({
            "step": step,
            "passed": observed["passed"],
            "failed_bounds": list(observed["failed_bounds"]),
            "metrics": dict(metrics),
            "views": observed["views"],
        })
        _event(
            "observation",
            task=task["id"],
            step=step,
            metrics=metrics,
            metric_passed=observed["passed"],
            failed_bounds=observed["failed_bounds"],
        )

    gif_receipt = _render_training_gif(task, frames, output)
    state = fixture.state_dict()
    finite = finite and _finite_tree(state)

    counts = {
        "generator": _count_updates(opt_g, gen.parameters()),
        "discriminator": _count_updates(opt_d, disc.parameters()),
        "prior": _count_updates(opt_g, prior.parameters()),
    }
    mechanisms = audit.receipt()
    hooks = opt_d.record.observed_steps == fixture.completed_steps and not mechanism_blockers(mechanisms)
    if trainer is not None:
        a2 = trainer.prior_mechanisms["a2"]
        hooks = hooks and (not a2["requested"] or (a2["enabled"] and trainer.latent_history is not None))
    guards = {
        "all_finite": finite,
        "optimizer_updates": counts,
        "hooks_exercised": hooks,
        "mechanism_audit": mechanisms,
        "unintended_rng_deviations": sum(row["unintended_rng_deviations"] for row in rng_audits),
    }

    evidence: dict[str, Any] = {
        "observations": observations,
        "live": observations[-1],
        "final_margins": observation_margins[-1]["margins"],
        "observation_margins": observation_margins,
        "host": host,
        "initial_parameters": initial_params,
        "batch_sequence_sha256": fixture.batch_sequence_sha256,
        "law5_contract": _contract_payload(kind, spec),
        "actual_training_gif": gif_receipt,
        "scoring_weights": "live",
        "guards": guards,
        "rng_audits": rng_audits,
        **executed_receipt(PUBLIC_PRIOR_CLEAN, eval_output_noise="clean"),
    }
    if recipe_owned_prior(task):
        evidence["prior_policy"] = prior_policy_receipt(context.recipe, prior)
    if optimizer_diagnostics is not None:
        evidence["optimizer_diagnostics"] = optimizer_diagnostics.receipt()

    checkpoint = {"fixture": state, "streams": context.streams.state_dict()}
    evidence["provenance_checkpoint"] = save_provenance_checkpoint(
        output, checkpoint, completed_steps=fixture.completed_steps
    )
    if task["execution"].get("produces_state", False):
        torch.save(checkpoint, output / "state.pt")

    receipt = {
        **context.receipt(),
        "api_components": list(fixture.api_components),
        "evidence": evidence,
        "cost": {
            "optimizer_updates": counts,
            "completed_steps": fixture.completed_steps,
            "adapter_loop_seconds": time.monotonic() - started,
            "phase_timing": timing.snapshot(),
        },
        "scope": "integration_demo_only" if is_prefix else "ordinary_full_task",
        "declared_task_updates": steps,
        "execution_limit": steps,
    }
    atomic_json(output / "adapter-receipt.json", receipt)
    return receipt
