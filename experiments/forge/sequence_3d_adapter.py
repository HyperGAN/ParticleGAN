"""Forge adapter and fail-closed contract validation for 3D-Tensor & Sequence-Transformer (rev 28) tasks."""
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
from .energy import active_energy_monitor
from .priors import prior_noise_sigma, prior_policy_receipt, recipe_owned_prior
from .sampling import PUBLIC_PRIOR_CLEAN, executed_receipt
from .state import state_digest
from .telemetry import PhaseTimer

ADAPTER = "sequence_3d"
SEQUENCE_3D_KINDS = frozenset({
    "cap_3d_tensor_reshape_and_op_parity",
    "cap_3d_discrete_cond_diversity",
    "cap_3d_transformer_margin_saturation",
    "cap_3d_sparse_critic_revival",
    "cap_3d_discrete_thermal_settling",
    "cap_3d_seq_probe_efficiency",
    "cap_3d_small_strata_dispersion",
    "cap_3d_mixed_cond_stratum_scaling",
    "seq3d_bytegan_transformer_stretch",
})

_VERIFIED_ORACLES: dict[str, bool] = {}


def _provider():
    from benchmarks.toy_audit import api_sequence_3d as provider

    return provider


def _spec_and_thresholds(kind: str) -> tuple[dict[str, Any], list[list[Any]]]:
    provider = _provider()
    if kind not in provider.SPECS or kind not in provider.THRESHOLDS:
        raise ValueError(f"sequence_3d provider missing spec or thresholds for {kind!r}")
    return deepcopy(provider.SPECS[kind]), deepcopy(provider.THRESHOLDS[kind])


def _verify_oracle_controls() -> None:
    provider = _provider()
    mod_file = getattr(provider, "__file__", None)
    digest = file_hash(Path(mod_file)) if mod_file and Path(mod_file).is_file() else "memory"
    if _VERIFIED_ORACLES.get(digest):
        return
    controls = provider.oracle_controls()
    if not isinstance(controls, dict) or not controls:
        raise ValueError("sequence_3d provider returned empty oracle_controls")
    for name, control in controls.items():
        if not isinstance(control, dict) or control.get("passed") is not control.get("expected_pass"):
            raise ValueError(f"sequence_3d scorer oracle control failed: {name}")
    _VERIFIED_ORACLES[digest] = True


def _contract_payload(kind: str, spec: dict[str, Any]) -> dict[str, Any]:
    res = spec["resources"]
    prior = spec["prior"]
    return {
        "schema_version": 1,
        "kind": kind,
        "law": str(spec["law"]),
        "capability": str(spec["capability"]),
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
        raise ValueError(f"sequence_3d task {kind} prior differs from its frozen specification")


def _validate_eval_block(
    kind: str,
    evaluation: dict[str, Any],
    expected_spec: dict[str, Any],
    expected_thresholds: list[list[Any]],
    *,
    is_prefix: bool,
) -> None:
    if evaluation.get("thresholds") != expected_thresholds:
        raise ValueError("sequence_3d evaluation.thresholds differ from the frozen scorer")
    expected_min_stable = int(expected_spec.get("minimum_stable_checks", 3))
    min_stable = evaluation.get("minimum_stable_checks")
    if type(min_stable) is not int or (not is_prefix and min_stable != expected_min_stable) or min_stable < 1:
        raise ValueError(f"sequence_3d task {kind} requires minimum_stable_checks == {expected_min_stable}")
    expected_obs = int(expected_spec.get("observations", 16))
    obs_count = evaluation.get("observations", expected_obs)
    if type(obs_count) is not int or obs_count < 1 or (not is_prefix and obs_count != expected_obs):
        raise ValueError(f"sequence_3d task {kind} requires {expected_obs} scheduled observations")
    expected_eval = int(expected_spec["eval_samples"])
    eval_samples = evaluation.get("eval_samples", expected_eval)
    if type(eval_samples) is not int or eval_samples < 16 or (not is_prefix and eval_samples != expected_eval):
        raise ValueError(f"sequence_3d task {kind} requires eval_samples == {expected_eval}")
    if evaluation.get("scoring_weights", "live") != "live":
        raise ValueError("sequence_3d tasks score live unaveraged weights")
    if evaluation.get("sampling_law") != expected_spec["sampling_law"]:
        raise ValueError("sequence_3d evaluation.sampling_law differs from frozen specification")


def _validate_host_spec(
    execution: dict[str, Any],
    expected_spec: dict[str, Any],
    *,
    is_prefix: bool,
) -> None:
    actual_spec = execution.get("host_definition")
    if not isinstance(actual_spec, dict):
        raise TypeError("sequence_3d execution.host_definition must be an object")
    steps = execution.get("steps")
    if type(steps) is not int or steps < 1:
        raise ValueError("sequence_3d execution.steps must be a positive integer")
    if is_prefix:
        expected_cmp = deepcopy(expected_spec)
        for field in ("steps", "eval_samples", "observations", "minimum_stable_checks"):
            if field in actual_spec:
                expected_cmp[field] = actual_spec[field]
        if actual_spec != expected_cmp:
            raise ValueError("sequence_3d host_definition differs from the frozen task specification")
    elif actual_spec != expected_spec or steps != int(expected_spec["steps"]):
        raise ValueError("sequence_3d host_definition or step budget differs from the frozen specification")


def _validate_sources(evaluation: dict[str, Any], root: Path | None) -> None:
    if root is None:
        return
    for rel_path, expected_sha in evaluation.get("sources", {}).items():
        if file_hash(Path(root) / rel_path) != expected_sha:
            raise ValueError(f"sequence_3d source binding differs: {rel_path}")


def validate_task(
    task: dict[str, Any],
    *,
    root: Path | None = None,
    allow_software_prefix: bool = False,
) -> dict[str, Any]:
    if not isinstance(task, dict) or task.get("adapter") != ADAPTER:
        raise ValueError(f"sequence_3d validator requires adapter == {ADAPTER!r}")
    execution = task.get("execution")
    evaluation = task.get("evaluation")
    if not isinstance(execution, dict) or not isinstance(evaluation, dict):
        raise TypeError("sequence_3d task requires execution and evaluation objects")

    kind = evaluation.get("kind")
    if not isinstance(kind, str) or kind not in SEQUENCE_3D_KINDS:
        raise ValueError(f"unsupported sequence_3d evaluation.kind: {kind!r}")
    if execution.get("host") != kind:
        raise ValueError("sequence_3d execution.host must match evaluation.kind")

    expected_spec, expected_thresholds = _spec_and_thresholds(kind)
    is_prefix = allow_software_prefix and str(task.get("id", "")).endswith("-software-prefix")
    _validate_host_spec(execution, expected_spec, is_prefix=is_prefix)
    if not recipe_owned_prior(task):
        raise ValueError("sequence_3d tasks require prior_contract='recipe_owned_v1'")
    _validate_prior_block(kind, execution, expected_spec["prior"])
    _validate_eval_block(kind, evaluation, expected_spec, expected_thresholds, is_prefix=is_prefix)
    _validate_sources(evaluation, root)
    _verify_oracle_controls()
    return expected_spec


def sequence_3d_context(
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
        raise CapabilityError(["sequence_3d requires named deterministic_orthogonal initialization"])
    if context.recipe.prior_code_law != "table":
        raise CapabilityError(["sequence_3d requires Recipe.prior_code_law == 'table'"])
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
            f"sequence_3d task {spec['kind']} requires effective "
            f"{expected_prior['kind']}(sigma={expected_sigma}, standardize={expected_prior['standardize']})"
        ])
    if (
        context.recipe.model != "gan"
        or context.recipe.conditioning != "scalar"
        or context.recipe.encoder_mode != "none"
        or context.recipe.row_policy != "independent"
    ):
        raise CapabilityError([
            "sequence_3d requires model='gan', conditioning='scalar', "
            "encoder_mode='none', row_policy='independent'"
        ])
    return context


def preflight(task: dict[str, Any], candidate: dict[str, Any], *, root: Path | None = None) -> list[str]:
    try:
        sequence_3d_context(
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
        spec = validate_task(
            task,
            allow_software_prefix=str(task.get("id", "")).endswith("-software-prefix"),
        )
    except (ValueError, TypeError, KeyError) as error:
        return "INVALID", str(error)

    kind = task["evaluation"]["kind"]
    expected_contract = _contract_payload(kind, spec)
    observed = evidence.get("sequence_3d_contract")
    if not isinstance(observed, dict):
        return "INCOMPLETE", "missing observed sequence_3d execution contract"
    if observed != expected_contract:
        return "INVALID", "observed sequence_3d contract differs from the frozen task"
    if evidence.get("scoring_weights") != "live" or evidence.get("executed_scoring_weights") != "live":
        return "INVALID", "sequence_3d requires live scoring weights"

    gif = evidence.get("actual_training_gif")
    if not isinstance(gif, dict) or not isinstance(gif.get("sha256"), str) or not gif["sha256"]:
        return "INCOMPLETE", "missing actual-training GIF"

    steps = int(task["execution"]["steps"])
    count = int(task["evaluation"].get("observations", spec.get("observations", 16)))
    expected_steps = sorted({math.ceil(i * steps / count) for i in range(1, count + 1)})
    points = evidence.get("observations")
    if not isinstance(points, list) or [pt.get("step") for pt in points if isinstance(pt, dict)] != expected_steps:
        return "INCOMPLETE", f"all {len(expected_steps)} declared sequence_3d checkpoints are required"
    live = evidence.get("live")
    if not isinstance(live, dict) or live.get("step") != steps:
        return "INCOMPLETE", "final live metrics at the complete update budget are required"
    return None


def _render_training_gif(task: dict[str, Any], frames: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    from benchmarks.toy_audit.api_run import render_gif

    steps = int(task["execution"]["steps"])
    min_stable = int(task["evaluation"].get("minimum_stable_checks", 3))
    obs_target = int(task["evaluation"].get("observations", 16))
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


def _fixture_primary_handles(fixture) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    trainer = getattr(fixture, "trainer", None)
    if trainer is not None:
        return (trainer.G, trainer.D, trainer.prior, trainer.opt_g, trainer.opt_d, trainer.penalty, trainer)
    return (fixture.G, fixture.D, fixture.prior, fixture.opt_g, fixture.opt_d, fixture.penalty, None)


def _finite_sequence_3d_state(value: Any, *, key: str | None = None) -> bool:
    """Strict finiteness over fixture checkpoints with the single narrow unvisited atomic-ledger sentinel.

    ``unified_v21`` initializes ``atomic_ledger.row_dist`` to ``+inf`` for rows whose
    ``row_chart < 0`` (never sampled yet during short prefix runs). Visited rows
    (``row_chart >= 0``), ``NaN``, ``-inf``, and every other tensor/float in the
    checkpoint must remain strictly finite.
    """
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all()) if value.is_floating_point() else True
    if isinstance(value, dict):
        if key == "atomic_ledger" and isinstance(value.get("row_chart"), torch.Tensor) and isinstance(value.get("row_dist"), torch.Tensor):
            rc = value["row_chart"]
            rd = value["row_dist"]
            if rc.shape == rd.shape and rd.is_floating_point():
                visited = rc >= 0
                if bool(visited.any()) and not bool(torch.isfinite(rd[visited]).all()):
                    return False
                unvisited = ~visited
                if bool(unvisited.any()) and bool((torch.isnan(rd[unvisited]) | torch.isneginf(rd[unvisited])).any()):
                    return False
                return all(
                    _finite_sequence_3d_state(v, key=str(k))
                    for k, v in value.items()
                    if k != "row_dist"
                )
        return all(_finite_sequence_3d_state(v, key=str(k)) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return all(_finite_sequence_3d_state(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def _record_steps_match(opt_d, expected_steps: int) -> bool:
    rec = getattr(opt_d, "record", None)
    if rec is None:
        return True
    return int(getattr(rec, "observed_steps", expected_steps)) == int(expected_steps)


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
    from benchmarks.toy_audit import api_contract
    from .adapters import _checkpoints, _event, _finite_tree, _host_receipt
    from .mechanisms import MechanismAudit, mechanism_blockers
    from .optimizer_diagnostics import attach

    is_prefix = str(task.get("id", "")).endswith("-software-prefix")
    context = sequence_3d_context(request, task, device, allow_software_prefix=is_prefix)
    kind = task["evaluation"]["kind"]
    spec = task["execution"]["host_definition"]
    steps = int(task["execution"]["steps"])
    eval_samples = int(task["evaluation"].get("eval_samples", spec["eval_samples"]))
    seed = int((request.get("protocol") or {}).get("seed", 0))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    provider = _provider()
    fixture = provider.build_case(
        kind,
        device=context.device,
        seed=seed,
        max_steps=steps,
        components=context,
        spec_override=spec if is_prefix else None,
    )
    gen, disc, prior, opt_g, opt_d, penalty, trainer = _fixture_primary_handles(fixture)
    aux_trainers = dict(sorted((getattr(fixture, "aux_trainers", None) or {}).items()))
    aux_components = dict(sorted((getattr(fixture, "aux_components", None) or {}).items()))

    if trainer is not None:
        orig_step = trainer.step

        def _audited_step(real, *, generator_real=None, collect_stats=False):
            del collect_stats
            return orig_step(real, generator_real=generator_real, collect_stats=True)

        trainer.step = _audited_step

    aux_step_updates: dict[str, dict[str, Any]] = {}
    for aux_name, aux_trainer in aux_trainers.items():
        orig_aux_step = aux_trainer.step

        def _make_aux_audited_step(name, orig):
            def _wrapped(real, *, generator_real=None, collect_stats=False):
                del collect_stats
                out = orig(real, generator_real=generator_real, collect_stats=True)
                aux_step_updates[name] = out
                return out

            return _wrapped

        aux_trainer.step = _make_aux_audited_step(aux_name, orig_aux_step)

    initial_params = {
        role: state_digest(dict(model.named_parameters()))
        for role, model in (("generator", gen), ("discriminator", disc), ("prior", unwrap_prior(prior)))
    }
    aux_initial_params: dict[str, dict[str, str]] = {}
    for aux_name, aux_trainer in aux_trainers.items():
        aux_initial_params[aux_name] = {
            role: state_digest(dict(model.named_parameters()))
            for role, model in (
                ("generator", aux_trainer.G),
                ("discriminator", aux_trainer.D),
                ("prior", unwrap_prior(aux_trainer.prior)),
            )
        }
    for aux_name, aux_arm in aux_components.items():
        aux_initial_params[aux_name] = {
            role: state_digest(dict(model.named_parameters()))
            for role, model in (
                ("generator", aux_arm.G),
                ("discriminator", aux_arm.D),
                ("prior", unwrap_prior(aux_arm.prior)),
            )
        }

    host = _host_receipt(spec, None, gen, disc)
    host["initial_prior_sha256"] = state_digest(prior.state_dict())

    checkpoints = set(_checkpoints(task))
    audit = MechanismAudit(context.recipe, opt_d, [opt_g])
    aux_audits = {
        aux_name: MechanismAudit(aux_trainer.recipe, aux_trainer.opt_d, [aux_trainer.opt_g])
        for aux_name, aux_trainer in aux_trainers.items()
    }
    aux_comp_audits = {
        aux_name: MechanismAudit(aux_arm.recipe, aux_arm.opt_d, [aux_arm.opt_g])
        for aux_name, aux_arm in aux_components.items()
    }
    timing = PhaseTimer(
        synchronize=(lambda: torch.cuda.synchronize(context.device))
        if context.device.type == "cuda"
        else None
    )
    optimizer_diagnostics = attach(
        {"G": opt_g, "D": opt_d},
        disc,
        output,
        checkpoints,
        prior=prior,
    )

    observations: list[dict[str, Any]] = []
    observation_margins: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    rng_audits: list[dict[str, Any]] = []
    started = time.monotonic()
    finite = True
    energy_mon = active_energy_monitor()

    for step in range(1, steps + 1):
        aux_step_updates.clear()
        with timing.measure("training_updates"):
            update = fixture.step()
        finite = finite and _finite_tree(update)
        p_stats = (
            update.get("penalty_stats")
            if isinstance(update, dict) and isinstance(update.get("penalty_stats"), dict)
            else getattr(penalty, "last_stats", None)
        )
        audit.observe_penalty(p_stats or {})
        for aux_name, aux_trainer in aux_trainers.items():
            aux_update = aux_step_updates.get(aux_name)
            if aux_update is None:
                raise RuntimeError(f"paired aux_trainer {aux_name!r} did not step on {kind} step {step}")
            finite = finite and _finite_tree(aux_update)
            aux_p_stats = (
                aux_update.get("penalty_stats")
                if isinstance(aux_update, dict) and isinstance(aux_update.get("penalty_stats"), dict)
                else getattr(getattr(aux_trainer, "penalty", None), "last_stats", None)
            )
            aux_audits[aux_name].observe_penalty(aux_p_stats or {})
        for aux_name, aux_arm in aux_components.items():
            aux_p_stats = getattr(getattr(aux_arm, "penalty", None), "last_stats", None)
            aux_comp_audits[aux_name].observe_penalty(aux_p_stats or {})
        if not finite:
            raise FloatingPointError(f"nonfinite sequence_3d public-API update on {kind}")
        if step not in checkpoints:
            continue

        if energy_mon is not None:
            energy_mon.record_checkpoint(step)

        before = context.streams.audit()
        global_before = torch.get_rng_state().clone()
        cuda_before = (
            torch.cuda.get_rng_state(context.device).clone()
            if context.device.type == "cuda"
            else None
        )
        with timing.measure("evaluation"):
            raw_observed = fixture.observe(n=eval_samples, seed=seed + 10000)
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
    finite = finite and _finite_sequence_3d_state(state)

    counts = {
        "generator": _count_updates(opt_g, gen.parameters()),
        "discriminator": _count_updates(opt_d, disc.parameters()),
        "prior": _count_updates(opt_g, prior.parameters()),
    }
    mechanisms = audit.receipt()
    primary_hooks = _record_steps_match(opt_d, fixture.completed_steps) and not mechanism_blockers(mechanisms)
    if trainer is not None:
        a2 = trainer.prior_mechanisms["a2"]
        primary_hooks = primary_hooks and (not a2["requested"] or (a2["enabled"] and trainer.latent_history is not None))

    aux_guards: dict[str, dict[str, Any]] = {}
    for aux_name, aux_trainer in aux_trainers.items():
        aux_counts = {
            "generator": _count_updates(aux_trainer.opt_g, aux_trainer.G.parameters()),
            "discriminator": _count_updates(aux_trainer.opt_d, aux_trainer.D.parameters()),
            "prior": _count_updates(aux_trainer.opt_g, aux_trainer.prior.parameters()),
        }
        aux_mech = aux_audits[aux_name].receipt()
        aux_a2 = aux_trainer.prior_mechanisms["a2"]
        aux_hooks = (
            aux_trainer.completed_steps == steps
            and _record_steps_match(aux_trainer.opt_d, aux_trainer.completed_steps)
            and (not aux_a2["requested"] or (aux_a2["enabled"] and aux_trainer.latent_history is not None))
            and not mechanism_blockers(aux_mech)
        )
        aux_guards[aux_name] = {
            "completed_steps": int(aux_trainer.completed_steps),
            "expected_steps": int(steps),
            "optimizer_updates": aux_counts,
            "hooks_exercised": aux_hooks,
            "mechanism_audit": aux_mech,
        }
    for aux_name, aux_arm in aux_components.items():
        aux_counts = {
            "generator": _count_updates(aux_arm.opt_g, aux_arm.G.parameters()),
            "discriminator": _count_updates(aux_arm.opt_d, aux_arm.D.parameters()),
            "prior": _count_updates(aux_arm.opt_g, aux_arm.prior.parameters()),
        }
        aux_mech = aux_comp_audits[aux_name].receipt()
        aux_hooks = (
            aux_arm.policy.completed_steps == fixture.completed_steps
            and _record_steps_match(aux_arm.opt_d, aux_arm.policy.completed_steps)
            and not mechanism_blockers(aux_mech)
        )
        aux_guards[aux_name] = {
            "completed_steps": int(aux_arm.policy.completed_steps),
            "expected_steps": int(steps),
            "optimizer_updates": aux_counts,
            "hooks_exercised": aux_hooks,
            "mechanism_audit": aux_mech,
        }

    hooks = primary_hooks and all(entry["hooks_exercised"] for entry in aux_guards.values())
    guards: dict[str, Any] = {
        "all_finite": finite,
        "optimizer_updates": counts,
        "hooks_exercised": hooks,
        "mechanism_audit": mechanisms,
        "unintended_rng_deviations": sum(row["unintended_rng_deviations"] for row in rng_audits),
        **({"aux_trainers": aux_guards} if aux_guards else {}),
    }

    evidence: dict[str, Any] = {
        "observations": observations,
        "live": observations[-1],
        "final_margins": observation_margins[-1]["margins"],
        "observation_margins": observation_margins,
        "host": host,
        "initial_parameters": initial_params,
        **({"aux_initial_parameters": aux_initial_params} if aux_initial_params else {}),
        "batch_sequence_sha256": fixture.batch_sequence_sha256,
        "sequence_3d_contract": _contract_payload(kind, spec),
        "actual_training_gif": gif_receipt,
        "scoring_weights": "live",
        "executed_scoring_weights": "live",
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
