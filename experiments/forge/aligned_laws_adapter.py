"""Forge adapter and fail-closed contract validation for Aligned Laws (Schema v2) probes."""
from __future__ import annotations

from copy import deepcopy
from importlib import import_module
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
from .sampling import ENUMERATED_PRIOR_CLEAN, PUBLIC_PRIOR_CLEAN, executed_receipt
from .state import state_digest
from .telemetry import PhaseTimer

ALIGNED_LAWS_123_KINDS = frozenset({
    "fl_law3_obs_indep_mask_v2",
    "fl_law3_metric_intrinsic_d64_v2",
    "fl_law2_dissip_codim1_v2",
    "fl_law2_deriv_gn_vit_sprites_v3",
    "fl_law2_deriv_smooth_vit",
    "fl_law3_metric_orphan_d32_v3",
    "fl_law1_chart_smooth_and_atomic",
    "fl_law3_fiber_cond_and_bigan",
    "fl_law3_cond_fiber_tail",
    "fl_law3_bigan_continuous_inv",
})

ALIGNED_LAWS_45_KINDS = frozenset({
    "fl_law4_cond_swap_deep_critic_v2",
    "fl_law4_cond_resbn_conv1x1_v3",
    "fl_law4_realize_width_trust_kreiss",
    "fl_law4_narrow_trust_kreiss",
    "fl_law4_bn_conv_stability",
    "fl_law4_cond_scale_shock_and_nvfp4",
    "fl_law5_energy_action_frontier",
})

ALIGNED_LAWS_KINDS = ALIGNED_LAWS_123_KINDS | ALIGNED_LAWS_45_KINDS

_ALLOWED_SAMPLING_LAWS = frozenset({
    PUBLIC_PRIOR_CLEAN,
    ENUMERATED_PRIOR_CLEAN,
})

_VERIFIED_ORACLES: dict[tuple[str, str], bool] = {}


def provider_module_name(kind: str) -> str:
    if kind in ALIGNED_LAWS_123_KINDS:
        return "benchmarks.toy_audit.api_aligned_laws_123"
    if kind in ALIGNED_LAWS_45_KINDS:
        return "benchmarks.toy_audit.api_aligned_laws_45"
    raise ValueError(f"unsupported aligned_laws task kind: {kind!r}")


def _provider_module(kind: str):
    return import_module(provider_module_name(kind))


def _spec_and_thresholds(kind: str) -> tuple[dict[str, Any], list[list[Any]]]:
    mod = _provider_module(kind)
    if kind not in mod.SPECS or kind not in mod.THRESHOLDS:
        raise ValueError(f"aligned_laws provider missing spec or thresholds for {kind!r}")
    return deepcopy(mod.SPECS[kind]), deepcopy(mod.THRESHOLDS[kind])


def expected_sampling_law(task: dict[str, Any]) -> str:
    kind = task.get("evaluation", {}).get("kind")
    if not isinstance(kind, str) or kind not in ALIGNED_LAWS_KINDS:
        raise ValueError(f"unsupported aligned_laws evaluation kind: {kind!r}")
    spec, _ = _spec_and_thresholds(kind)
    law = spec.get("sampling_law")
    if law not in _ALLOWED_SAMPLING_LAWS:
        raise ValueError(f"aligned_laws task {kind!r} has unsupported sampling_law: {law!r}")
    return law


def _verify_oracle_controls(kind: str) -> None:
    mod = _provider_module(kind)
    mod_file = getattr(mod, "__file__", None)
    digest = file_hash(Path(mod_file)) if mod_file and Path(mod_file).is_file() else "memory"
    cache_key = (mod.__name__, digest)
    if _VERIFIED_ORACLES.get(cache_key):
        return
    controls = mod.oracle_controls()
    if not isinstance(controls, dict) or not controls:
        raise ValueError(f"aligned_laws provider {mod.__name__} returned empty oracle_controls")
    for name, control in controls.items():
        if not isinstance(control, dict) or control.get("passed") is not control.get("expected_pass"):
            raise ValueError(f"aligned_laws scorer oracle control failed: {name}")
    _VERIFIED_ORACLES[cache_key] = True


def _contract_payload(kind: str, spec: dict[str, Any]) -> dict[str, Any]:
    res = spec["resources"]
    prior = spec["prior"]
    return {
        "schema_version": 2,
        "kind": kind,
        "law": str(spec["law"]),
        "execution_path": str(spec.get("execution_path", "public_trainer")),
        "prior_kind": str(prior["kind"]),
        "prior_sigma": float(prior["sigma"]),
        "num_particles": int(res["num_particles"]),
        "z_dim": int(res["z_dim"]),
        "batch_size": int(res["batch_size"]),
        "sampling_law": str(spec["sampling_law"]),
    }


def validate_task(
    task: dict[str, Any],
    *,
    root: Path | None = None,
    allow_software_prefix: bool = False,
) -> dict[str, Any]:
    if not isinstance(task, dict) or task.get("adapter") != "aligned_laws":
        raise ValueError("aligned_laws validator requires adapter == 'aligned_laws'")
    execution = task.get("execution")
    evaluation = task.get("evaluation")
    if not isinstance(execution, dict) or not isinstance(evaluation, dict):
        raise TypeError("aligned_laws task requires execution and evaluation objects")

    kind = evaluation.get("kind")
    if not isinstance(kind, str) or kind not in ALIGNED_LAWS_KINDS:
        raise ValueError(f"unsupported aligned_laws evaluation.kind: {kind!r}")
    if execution.get("host") != kind:
        raise ValueError("aligned_laws execution.host must match evaluation.kind")

    expected_spec, expected_thresholds = _spec_and_thresholds(kind)
    actual_spec = execution.get("host_definition")
    if not isinstance(actual_spec, dict):
        raise TypeError("aligned_laws execution.host_definition must be an object")

    is_prefix = allow_software_prefix and str(task.get("id", "")).endswith("-software-prefix")
    steps = execution.get("steps")
    if type(steps) is not int or steps < 1:
        raise ValueError("aligned_laws execution.steps must be a positive integer")
    if is_prefix:
        expected_cmp = {**expected_spec, "steps": actual_spec.get("steps", expected_spec["steps"])}
        if actual_spec != expected_cmp:
            raise ValueError("aligned_laws host_definition differs from the frozen task specification")
    else:
        if actual_spec != expected_spec or steps != int(expected_spec["steps"]):
            raise ValueError("aligned_laws host_definition or step budget differs from the frozen specification")

    if not recipe_owned_prior(task):
        raise ValueError("aligned_laws tasks require prior_contract='recipe_owned_v1'")
    expected_prior = expected_spec["prior"]
    prior = execution.get("prior")
    if (
        not isinstance(prior, dict)
        or prior.get("kind") != expected_prior["kind"]
        or float(prior.get("sigma", -1.0)) != float(expected_prior["sigma"])
        or prior.get("standardize") is not expected_prior["standardize"]
        or "learnable" in prior
    ):
        raise ValueError(f"aligned_laws task {kind} prior differs from its frozen specification")
    if prior["kind"] == "particle_cloud":
        if (
            float(prior["sigma"]) != 0.0
            or prior["standardize"] is not False
            or not isinstance(prior.get("exception_reason"), str)
            or not prior["exception_reason"].strip()
        ):
            raise ValueError(
                "aligned_laws particle_cloud tasks require sigma=0.0, standardize=False, and exception_reason"
            )

    if evaluation.get("thresholds") != expected_thresholds:
        raise ValueError("aligned_laws evaluation.thresholds differ from the frozen scorer")
    expected_min_stable = int(expected_spec.get("minimum_stable_checks", 5))
    min_stable = evaluation.get("minimum_stable_checks")
    if type(min_stable) is not int or min_stable != expected_min_stable:
        raise ValueError(f"aligned_laws task {kind} requires minimum_stable_checks == {expected_min_stable}")
    expected_obs = int(expected_spec.get("observations", 24))
    obs_count = evaluation.get("observations", expected_obs)
    if type(obs_count) is not int or obs_count < 1 or (not is_prefix and obs_count != expected_obs):
        raise ValueError(f"aligned_laws task {kind} requires {expected_obs} scheduled observations")
    expected_eval_samples = int(expected_spec["eval_samples"])
    eval_samples = evaluation.get("eval_samples", expected_eval_samples)
    if type(eval_samples) is not int or eval_samples < 1 or (not is_prefix and eval_samples != expected_eval_samples):
        raise ValueError(f"aligned_laws task {kind} requires eval_samples == {expected_eval_samples}")
    if evaluation.get("scoring_weights", "live") != "live":
        raise ValueError("aligned_laws tasks score live unaveraged weights")
    if evaluation.get("sampling_law") != expected_spec["sampling_law"]:
        raise ValueError("aligned_laws evaluation.sampling_law differs from frozen specification")

    if root is not None:
        for rel_path, expected_sha in evaluation.get("sources", {}).items():
            if file_hash(Path(root) / rel_path) != expected_sha:
                raise ValueError(f"aligned_laws source binding differs: {rel_path}")

    _verify_oracle_controls(kind)
    return expected_spec


def aligned_laws_context(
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
        raise CapabilityError(["aligned_laws requires named deterministic_orthogonal initialization"])
    if context.recipe.prior_code_law != "table":
        raise CapabilityError(["aligned_laws requires Recipe.prior_code_law == 'table'"])
    expected_prior = spec["prior"]
    if context.prior_config.get("kind") != expected_prior["kind"]:
        raise CapabilityError([f"aligned_laws task {spec['kind']} requires prior kind {expected_prior['kind']!r}"])
    expected_sigma = float(expected_prior["sigma"])
    raw_sigma = context.prior_config.get("sigma")
    effective_sigma = prior_noise_sigma(context.prior_config)
    if expected_prior["kind"] == "particle_cloud":
        if (
            raw_sigma is None
            or isinstance(raw_sigma, bool)
            or not math.isfinite(float(raw_sigma))
            or float(raw_sigma) != 0.0
            or effective_sigma != 0.0
        ):
            raise CapabilityError([f"aligned_laws task {spec['kind']} requires an effective zero-sigma ParticlePrior"])
    elif expected_prior["kind"] == "mog":
        if (
            raw_sigma is None
            or isinstance(raw_sigma, bool)
            or not math.isfinite(float(raw_sigma))
            or float(raw_sigma) <= 0.0
            or not math.isclose(float(raw_sigma), expected_sigma, rel_tol=0.0, abs_tol=1e-12)
            or not math.isclose(float(effective_sigma), expected_sigma, rel_tol=0.0, abs_tol=1e-12)
        ):
            raise CapabilityError([
                f"aligned_laws task {spec['kind']} requires MoG prior sigma == {expected_sigma} "
                f"(got sigma={raw_sigma!r}, effective={effective_sigma!r})"
            ])
        if bool(context.prior_config.get("standardize")) is not bool(expected_prior["standardize"]):
            raise CapabilityError([
                f"aligned_laws task {spec['kind']} requires MoG prior standardize == {expected_prior['standardize']!r}"
            ])
    if spec.get("execution_path") == "public_components":
        if (
            context.recipe.model != "gan"
            or context.recipe.conditioning != "scalar"
            or context.recipe.encoder_mode != "none"
            or context.recipe.row_policy != "independent"
        ):
            raise CapabilityError([
                "aligned_laws public_components requires model='gan', conditioning='scalar', "
                "encoder_mode='none', row_policy='independent'"
            ])
    return context


def preflight(task: dict[str, Any], candidate: dict[str, Any], *, root: Path | None = None) -> list[str]:
    try:
        aligned_laws_context(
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
    observed = evidence.get("aligned_laws_contract")
    if not isinstance(observed, dict):
        return "INCOMPLETE", "missing observed aligned_laws execution contract"
    if observed != expected_contract:
        return "INVALID", "observed aligned_laws contract differs from the frozen task"

    gif = evidence.get("actual_training_gif")
    if not isinstance(gif, dict) or not isinstance(gif.get("sha256"), str) or not gif["sha256"]:
        return "INCOMPLETE", "missing actual-training GIF"

    steps = int(task["execution"]["steps"])
    count = int(task["evaluation"].get("observations", spec.get("observations", 24)))
    expected_steps = sorted({math.ceil(i * steps / count) for i in range(1, count + 1)})
    points = evidence.get("observations")
    if not isinstance(points, list) or [pt.get("step") for pt in points if isinstance(pt, dict)] != expected_steps:
        return "INCOMPLETE", f"all {len(expected_steps)} declared aligned_laws checkpoints are required"
    live = evidence.get("live")
    if not isinstance(live, dict) or live.get("step") != steps:
        return "INCOMPLETE", "final live metrics at the complete update budget are required"
    return None


def evaluate_cohort_energy_gate(
    spec: dict[str, Any],
    energy_summary: dict[str, Any] | None,
    *,
    conv_joules_per_step: float | None = None,
) -> dict[str, Any]:
    """Evaluate optional cohort-keyed NVML energy gates without pooling GPUs or fabricating CPU FAIL."""
    profiles = spec.get("energy_gate_profiles")
    if not isinstance(profiles, dict) or not profiles:
        return {"nvml_energy_gate_status": "NOT_APPLICABLE"}
    if not isinstance(energy_summary, dict):
        return {"nvml_energy_gate_status": "UNCALIBRATED_COHORT", "reason": "nvml telemetry unavailable"}
    gpu_name = energy_summary.get("gpu_name")
    contended = energy_summary.get("contended")
    if contended is True:
        return {
            "nvml_energy_gate_status": "UNCALIBRATED_COHORT",
            "gpu_name": gpu_name,
            "reason": "contended GPU cannot qualify energy gate",
        }
    if not isinstance(gpu_name, str) or gpu_name not in profiles:
        return {
            "nvml_energy_gate_status": "UNCALIBRATED_COHORT",
            "gpu_name": gpu_name,
            "reason": f"gpu cohort {gpu_name!r} has no calibrated energy_gate_profile",
        }
    profile = profiles[gpu_name]
    failures: list[str] = []
    max_j_sust = profile.get("max_joules_to_sustained_pass")
    j_sust = energy_summary.get("joules_to_sustained_pass")
    if isinstance(max_j_sust, (int, float)):
        if not isinstance(j_sust, (int, float)) or not math.isfinite(float(j_sust)) or float(j_sust) > float(max_j_sust):
            failures.append(f"joules_to_sustained_pass <= {max_j_sust}")
    max_conv_j = profile.get("max_conv_joules_per_step")
    if isinstance(max_conv_j, (int, float)) and conv_joules_per_step is not None:
        if not math.isfinite(float(conv_joules_per_step)) or float(conv_joules_per_step) > float(max_conv_j):
            failures.append(f"conv_joules_per_step <= {max_conv_j}")
    return {
        "nvml_energy_gate_status": "PASS" if not failures else "FAIL",
        "gpu_name": gpu_name,
        "profile": dict(profile),
        "failed_bounds": failures,
    }


def _task_energy_gate_spec(task: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(task, dict):
        return None
    for section in (task.get("evaluation"), (task.get("execution") or {}).get("host_definition")):
        if isinstance(section, dict) and isinstance(section.get("energy_gate_profiles"), dict) and section["energy_gate_profiles"]:
            return {"energy_gate_profiles": section["energy_gate_profiles"]}
    return None


def attach_cohort_energy_gate(
    task: dict[str, Any] | None,
    result: dict[str, Any],
    energy_summary: dict[str, Any] | None,
    *,
    conv_joules_per_step: float | None = None,
) -> dict[str, Any] | None:
    """Evaluate and attach cohort_energy_gate AFTER outer NVML telemetry is collected."""
    spec = _task_energy_gate_spec(task)
    if spec is None:
        return None
    gate = evaluate_cohort_energy_gate(
        spec,
        energy_summary,
        conv_joules_per_step=conv_joules_per_step,
    )
    if isinstance(result, dict):
        result["cohort_energy_gate"] = gate
        ev = result.get("evidence")
        if isinstance(ev, dict):
            ev["cohort_energy_gate"] = gate
    return gate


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


def _fixture_primary_handles(fixture) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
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
    from benchmarks.toy_audit import api_contract
    from .adapters import _checkpoints, _event, _finite_tree, _host_receipt
    from .mechanisms import MechanismAudit, mechanism_blockers
    from .optimizer_diagnostics import attach

    is_prefix = str(task.get("id", "")).endswith("-software-prefix")
    context = aligned_laws_context(request, task, device, allow_software_prefix=is_prefix)
    kind = task["evaluation"]["kind"]
    spec = task["execution"]["host_definition"]
    steps = int(task["execution"]["steps"])
    eval_samples = int(task["evaluation"].get("eval_samples", spec["eval_samples"]))
    seed = int((request.get("protocol") or {}).get("seed", 0))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    mod = _provider_module(kind)
    fixture = mod.build_case(
        kind,
        device=context.device,
        seed=seed,
        max_steps=steps,
        components=context,
    )
    gen, disc, prior, opt_g, opt_d, penalty, trainer = _fixture_primary_handles(fixture)
    aux_trainers = dict(sorted((getattr(fixture, "aux_trainers", None) or {}).items()))
    aux_components = dict(sorted((getattr(fixture, "aux_components", None) or {}).items()))
    aux_step_limits = dict(getattr(fixture, "aux_step_limits", None) or {})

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
            aux_limit = min(steps, int(aux_step_limits.get(aux_name, steps)))
            aux_update = aux_step_updates.get(aux_name)
            if step <= aux_limit:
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
            raise FloatingPointError(f"nonfinite aligned_laws public-API update on {kind}")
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
        if hasattr(fixture, "record_observation_pass"):
            fixture.record_observation_pass(step, observed["metrics"])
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
    primary_hooks = opt_d.record.observed_steps == fixture.completed_steps and not mechanism_blockers(mechanisms)
    if trainer is not None:
        a2 = trainer.prior_mechanisms["a2"]
        primary_hooks = primary_hooks and (not a2["requested"] or (a2["enabled"] and trainer.latent_history is not None))

    aux_guards: dict[str, dict[str, Any]] = {}
    for aux_name, aux_trainer in aux_trainers.items():
        aux_expected = min(steps, int(aux_step_limits.get(aux_name, steps)))
        aux_counts = {
            "generator": _count_updates(aux_trainer.opt_g, aux_trainer.G.parameters()),
            "discriminator": _count_updates(aux_trainer.opt_d, aux_trainer.D.parameters()),
            "prior": _count_updates(aux_trainer.opt_g, aux_trainer.prior.parameters()),
        }
        aux_mech = aux_audits[aux_name].receipt()
        aux_a2 = aux_trainer.prior_mechanisms["a2"]
        aux_hooks = (
            aux_trainer.completed_steps == aux_expected
            and aux_trainer.opt_d.record.observed_steps == aux_trainer.completed_steps
            and (not aux_a2["requested"] or (aux_a2["enabled"] and aux_trainer.latent_history is not None))
            and not mechanism_blockers(aux_mech)
        )
        aux_guards[aux_name] = {
            "completed_steps": int(aux_trainer.completed_steps),
            "expected_steps": int(aux_expected),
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
            and aux_arm.opt_d.record.observed_steps == aux_arm.policy.completed_steps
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

    sampling_law = expected_sampling_law(task)
    evidence: dict[str, Any] = {
        "observations": observations,
        "live": observations[-1],
        "final_margins": observation_margins[-1]["margins"],
        "observation_margins": observation_margins,
        "host": host,
        "initial_parameters": initial_params,
        **({"aux_initial_parameters": aux_initial_params} if aux_initial_params else {}),
        "batch_sequence_sha256": fixture.batch_sequence_sha256,
        "aligned_laws_contract": _contract_payload(kind, spec),
        "actual_training_gif": gif_receipt,
        "scoring_weights": "live",
        "guards": guards,
        "rng_audits": rng_audits,
        **executed_receipt(sampling_law, eval_output_noise="clean"),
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
