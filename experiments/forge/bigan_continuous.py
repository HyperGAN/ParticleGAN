"""Forge adapter and fail-closed contract validation for ring16_bigan_continuous."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import time

import torch

from particlegan import unwrap_prior

from .api import CapabilityError, task_formulation_context
from .artifacts import save_provenance_checkpoint
from .contracts import atomic_json, file_hash
from .priors import prior_noise_sigma, prior_policy_receipt, recipe_owned_prior
from .sampling import JOINT_WORDS_CLEAN, executed_receipt
from .state import state_digest
from .telemetry import PhaseTimer

BIGAN_CONTINUOUS_KINDS = frozenset({"ring16_bigan_continuous"})


def _contract_payload(spec: dict) -> dict:
    res = spec["resources"]
    model = spec["model"]
    return {
        "schema_version": 1,
        "kind": "ring16_bigan_continuous",
        "adapter": "bigan_continuous",
        "prior_code_path": "MoGParticlePrior",
        "sigma": 0.1,
        "num_particles": int(res["num_particles"]),
        "z_dim": int(res["z_dim"]),
        "modes": int(spec["modes"]),
        "radius": float(spec["radius"]),
        "target_sigma": float(spec["sigma"]),
        "model_family": str(model["family"]),
    }


def validate_task(task: dict, *, root: Path | None = None, allow_software_prefix: bool = False) -> dict:
    from benchmarks.toy_audit.api_bigan_continuous import (
        HOST_DEFINITION,
        PRIOR_SIGMA,
        THRESHOLDS,
        bigan_continuous_oracle_controls,
    )

    if not isinstance(task, dict) or task.get("adapter") != "bigan_continuous":
        raise ValueError("bigan_continuous validator requires adapter == 'bigan_continuous'")
    execution = task.get("execution")
    evaluation = task.get("evaluation")
    if not isinstance(execution, dict) or not isinstance(evaluation, dict):
        raise TypeError("bigan_continuous task requires execution and evaluation objects")

    kind = evaluation.get("kind")
    if kind != "ring16_bigan_continuous":
        raise ValueError(f"bigan_continuous requires evaluation.kind == 'ring16_bigan_continuous', got {kind!r}")
    if execution.get("host") != kind:
        raise ValueError("bigan_continuous execution.host must match evaluation.kind")
    if execution.get("execution_path") != "public_components":
        raise ValueError("bigan_continuous requires execution.execution_path == 'public_components'")

    expected_spec = deepcopy(HOST_DEFINITION)
    actual_spec = execution.get("host_definition")
    if not isinstance(actual_spec, dict):
        raise TypeError("bigan_continuous execution.host_definition must be an object")

    is_prefix = allow_software_prefix and str(task.get("id", "")).endswith("-software-prefix")
    steps = execution.get("steps")
    if type(steps) is not int or steps < 1:
        raise ValueError("bigan_continuous execution.steps must be a positive integer")
    if is_prefix:
        expected_cmp = {**expected_spec, "steps": actual_spec.get("steps", expected_spec["steps"])}
        if actual_spec != expected_cmp:
            raise ValueError("bigan_continuous host_definition differs from the frozen task specification")
    else:
        if actual_spec != expected_spec or steps != expected_spec["steps"]:
            raise ValueError("bigan_continuous host_definition or step budget differs from the frozen specification")

    if not recipe_owned_prior(task):
        raise ValueError("bigan_continuous requires prior_contract='recipe_owned_v1'")
    prior = execution.get("prior")
    if (
        not isinstance(prior, dict)
        or prior.get("kind") != "mog"
        or float(prior.get("sigma", -1.0)) != PRIOR_SIGMA
        or prior.get("standardize") is not False
        or "learnable" in prior
    ):
        raise ValueError(
            f"bigan_continuous requires recipe-owned mog prior with sigma={PRIOR_SIGMA} and standardize=False"
        )

    if evaluation.get("thresholds") != THRESHOLDS:
        raise ValueError("bigan_continuous evaluation.thresholds differ from the frozen scorer")
    if evaluation.get("eval_samples") != expected_spec["eval_samples"]:
        raise ValueError("bigan_continuous eval_samples differs from the frozen host specification")
    min_stable = evaluation.get("minimum_stable_checks")
    if type(min_stable) is not int or min_stable != 5:
        raise ValueError("bigan_continuous requires minimum_stable_checks == 5")
    obs_count = evaluation.get("observations", 24)
    if type(obs_count) is not int or obs_count < 1 or (not is_prefix and obs_count != 24):
        raise ValueError("bigan_continuous requires 24 scheduled observations")
    if evaluation.get("scoring_weights", "live") != "live":
        raise ValueError("bigan_continuous scores live unaveraged weights")

    if root is not None:
        for rel_path, expected_sha in evaluation.get("sources", {}).items():
            if file_hash(Path(root) / rel_path) != expected_sha:
                raise ValueError(f"bigan_continuous source binding differs: {rel_path}")

    for name, control in bigan_continuous_oracle_controls().items():
        if control["passed"] is not control["expected_pass"]:
            raise ValueError(f"bigan_continuous scorer oracle control failed: {name}")
    return expected_spec


def bigan_continuous_context(
    request: dict,
    task: dict,
    device: str,
    *,
    root: Path | None = None,
    allow_software_prefix: bool = False,
):
    from benchmarks.toy_audit.api_bigan_continuous import PRIOR_SIGMA

    validate_task(task, root=root, allow_software_prefix=allow_software_prefix)
    context = task_formulation_context(
        request["candidate"], task, request.get("protocol"), device=device, root=root
    )
    if context.initializer != "deterministic_orthogonal":
        raise CapabilityError(["bigan_continuous requires named deterministic_orthogonal initialization"])
    if context.recipe.prior_code_law != "table":
        raise CapabilityError(["bigan_continuous requires Recipe.prior_code_law == 'table'"])
    if (
        context.prior_config.get("kind") != "mog"
        or float(context.prior_config.get("sigma", -1.0)) != PRIOR_SIGMA
        or prior_noise_sigma(context.prior_config) != PRIOR_SIGMA
    ):
        raise CapabilityError([f"bigan_continuous requires an effective MoGParticlePrior(sigma={PRIOR_SIGMA})"])
    if (
        context.recipe.model != "gan"
        or context.recipe.conditioning != "scalar"
        or context.recipe.encoder_mode != "none"
        or context.recipe.row_policy != "independent"
    ):
        raise CapabilityError([
            "bigan_continuous binds its own encoder and joint adversarial objective; "
            "requires model='gan', conditioning='scalar', encoder_mode='none', row_policy='independent'"
        ])
    return context


def preflight(task: dict, candidate: dict, *, root: Path | None = None) -> list[str]:
    try:
        bigan_continuous_context(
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


def grade(task: dict, evidence: dict) -> tuple[str, str] | None:
    try:
        spec = validate_task(task)
    except (ValueError, TypeError, KeyError) as error:
        return "INVALID", str(error)

    expected_contract = _contract_payload(spec)
    observed = evidence.get("bigan_continuous_contract")
    if not isinstance(observed, dict):
        return "INCOMPLETE", "missing observed bigan_continuous execution contract"
    if observed != expected_contract:
        return "INVALID", "observed bigan_continuous contract differs from the frozen task"

    gif = evidence.get("actual_training_gif")
    if not isinstance(gif, dict) or not isinstance(gif.get("sha256"), str) or not gif["sha256"]:
        return "INCOMPLETE", "missing actual-training GIF"

    steps = int(task["execution"]["steps"])
    count = int(task["evaluation"].get("observations", 24))
    expected_steps = sorted({math.ceil(i * steps / count) for i in range(1, count + 1)})
    points = evidence.get("observations")
    if not isinstance(points, list) or [pt.get("step") for pt in points if isinstance(pt, dict)] != expected_steps:
        return "INCOMPLETE", f"all {len(expected_steps)} declared bigan_continuous checkpoints are required"
    live = evidence.get("live")
    if not isinstance(live, dict) or live.get("step") != steps:
        return "INCOMPLETE", "final live metrics at the complete update budget are required"
    return None


def _render_training_gif(task: dict, frames: list[dict], output_dir: Path) -> dict:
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


def run(request: dict, task: dict, output_dir: Path, device: str) -> dict:
    from benchmarks.toy_audit.api_bigan_continuous import ContinuousBiGANFixture
    from .adapters import _checkpoints, _event, _finite_tree, _host_receipt
    from .mechanisms import MechanismAudit, mechanism_blockers
    from .optimizer_diagnostics import attach

    is_prefix = str(task.get("id", "")).endswith("-software-prefix")
    context = bigan_continuous_context(request, task, device, allow_software_prefix=is_prefix)
    spec = task["execution"]["host_definition"]
    steps = int(task["execution"]["steps"])
    eval_samples = int(task["evaluation"]["eval_samples"])
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    fixture = ContinuousBiGANFixture(
        device=context.device,
        seed=int((request.get("protocol") or {}).get("seed", 0)),
        recipe_name=None,
        max_steps=steps,
        components=context,
    )
    initial_params = {
        role: state_digest(dict(model.named_parameters()))
        for role, model in (
            ("generator", fixture.G),
            ("encoder", fixture.E),
            ("discriminator", fixture.D),
            ("prior", unwrap_prior(fixture.prior)),
        )
    }
    host = _host_receipt(spec, None, fixture.G, fixture.D)
    host["models"]["encoder"] = {
        "class": type(fixture.E).__module__ + "." + type(fixture.E).__qualname__,
        "parameters": sum(p.numel() for p in fixture.E.parameters()),
        "parameter_shapes": {name: list(p.shape) for name, p in fixture.E.named_parameters()},
        "initial_state_sha256": state_digest(fixture.E.state_dict()),
    }
    host["initial_prior_sha256"] = state_digest(fixture.prior.state_dict())

    checkpoints = set(_checkpoints(task))
    audit = MechanismAudit(context.recipe, fixture.opt_d, [fixture.opt_g])
    timing = PhaseTimer(
        synchronize=(lambda: torch.cuda.synchronize(context.device))
        if context.device.type == "cuda"
        else None
    )
    optimizer_diagnostics = attach(
        {"G": fixture.opt_g, "D": fixture.opt_d},
        fixture.D,
        output,
        checkpoints,
        prior=fixture.prior,
    )

    observations: list[dict] = []
    frames: list[dict] = []
    rng_audits: list[dict] = []
    started = time.monotonic()
    finite = True

    for step in range(1, steps + 1):
        with timing.measure("training_updates"):
            update = fixture.step()
        finite = finite and _finite_tree(update)
        audit.observe_penalty(fixture.penalty.last_stats)
        if not finite:
            raise FloatingPointError("nonfinite bigan_continuous public-API update")
        if step not in checkpoints:
            continue

        before = context.streams.audit()
        global_before = torch.get_rng_state().clone()
        cuda_before = (
            torch.cuda.get_rng_state(context.device).clone()
            if context.device.type == "cuda"
            else None
        )
        with timing.measure("evaluation"):
            observed = fixture.observe(n=eval_samples, seed=None)
        metrics = deepcopy(observed["metrics"])
        finite = finite and _finite_tree(metrics)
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
        rng_audits.append(rng_audit)

        row = {"step": step, **metrics}
        observations.append(row)
        frames.append(
            {
                "step": step,
                "passed": observed["passed"],
                "failed_bounds": list(observed["failed_bounds"]),
                "metrics": dict(metrics),
                "views": observed["views"],
            }
        )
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

    def _count(optimizer, parameters):
        values = [
            int(optimizer.state[p]["step"])
            for p in parameters
            if p in optimizer.state and "step" in optimizer.state[p]
        ]
        return min(values) if values else 0

    counts = {
        role: _count(opt, mod.parameters())
        for role, opt, mod in (
            ("generator", fixture.opt_g, fixture.G),
            ("encoder", fixture.opt_g, fixture.E),
            ("prior", fixture.opt_g, fixture.prior),
            ("discriminator", fixture.opt_d, fixture.D),
        )
    }
    mechanisms = audit.receipt()
    guards = {
        "all_finite": finite,
        "optimizer_updates": counts,
        "hooks_exercised": (
            fixture.opt_d.record.observed_steps == fixture.completed_steps
            and not mechanism_blockers(mechanisms)
        ),
        "mechanism_audit": mechanisms,
        "unintended_rng_deviations": sum(row["unintended_rng_deviations"] for row in rng_audits),
    }
    evidence = {
        "observations": observations,
        "live": observations[-1],
        "host": host,
        "initial_parameters": initial_params,
        "batch_sequence_sha256": fixture.batch_sequence_sha256,
        "bigan_continuous_contract": _contract_payload(spec),
        "actual_training_gif": gif_receipt,
        "scoring_weights": "live",
        "guards": guards,
        "rng_audits": rng_audits,
        **executed_receipt(JOINT_WORDS_CLEAN, eval_output_noise="clean"),
    }
    if recipe_owned_prior(task):
        evidence["prior_policy"] = prior_policy_receipt(context.recipe, fixture.prior)
    if fixture.transport is not None:
        evidence["component_transport"] = fixture.transport.state_dict()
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
