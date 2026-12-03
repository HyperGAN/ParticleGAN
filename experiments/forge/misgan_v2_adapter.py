"""Forge adapter for MisGAN v2 (recipe-owned prior_lr_mult without 0.02 host clamp).

Preserves legacy ``model_toy_adapter.py``, ``model_toy_v2_adapter.py``, and
``api_model_misgan.py`` byte-for-byte while giving ``model_misgan_four_mode_v2``
an explicit, fail-closed public-components adapter that honors each candidate
recipe's declared ``prior_lr_mult``.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import time
from typing import Any

import torch

from .api import CapabilityError, resolve_public_recipe, task_formulation_context
from .artifacts import manifest_artifacts
from .contracts import atomic_json, file_hash
from .priors import prior_policy_receipt, recipe_owned_prior
from .sampling import MODEL_TOY_CLEAN, executed_receipt
from .state import state_digest

_VERIFIED_ORACLES: dict[str, bool] = {}


def definition(task: dict[str, Any]) -> dict[str, Any]:
    from benchmarks.toy_audit import api_contract, api_model_misgan_v2

    host = task["execution"]["host_definition"]
    provider = host["provider"].removeprefix("benchmarks.toy_audit.")
    if provider != "api_model_misgan_v2":
        raise ValueError("public_api_misgan_v2 requires provider 'benchmarks.toy_audit.api_model_misgan_v2'")
    matches = [case for case in api_model_misgan_v2.list_cases() if case["id"] == host["case_id"]]
    if len(matches) != 1:
        raise ValueError("MisGAN v2 task must name exactly one executable case")
    return {**api_contract.validate_case(deepcopy(matches[0])), "provider": provider}


def _verify_oracle_controls() -> None:
    from benchmarks.toy_audit import api_model_misgan_v2

    mod_file = getattr(api_model_misgan_v2, "__file__", None)
    digest = file_hash(Path(mod_file)) if mod_file and Path(mod_file).is_file() else "memory"
    if _VERIFIED_ORACLES.get(digest):
        return
    controls = api_model_misgan_v2.oracle_controls()
    if not isinstance(controls, dict) or not controls:
        raise ValueError("MisGAN v2 provider returned empty oracle_controls")
    for name, ctrl in controls.items():
        if not isinstance(ctrl, dict) or ctrl.get("passed") is not ctrl.get("expected_pass"):
            raise ValueError(f"MisGAN v2 scorer oracle control failed: {name}")
    _VERIFIED_ORACLES[digest] = True


def _contract_payload(task: dict[str, Any]) -> dict[str, Any]:
    execution = task["execution"]
    host = execution["host_definition"]
    res = host["resources"]
    prior = execution["prior"]
    return {
        "schema_version": 2,
        "case_id": str(host["case_id"]),
        "execution_contract": str(host["execution_contract"]),
        "prior_lr_policy": str(execution["prior_lr_policy"]),
        "execution_path": str(execution["execution_path"]),
        "prior_kind": str(prior["kind"]),
        "prior_sigma": float(prior["sigma"]),
        "num_particles": int(res["num_particles"]),
        "z_dim": int(res["z_dim"]),
        "batch_size": int(res["batch_size"]),
    }


def test_verdict(spec: dict[str, Any], result: dict[str, Any] | None) -> dict[str, Any]:
    """Grade MisGAN v2 observation curves with sustained terminal checks (minimum_stable_checks=5)."""
    from .model_toy_v2_adapter import test_verdict as _v2_verdict

    return _v2_verdict(spec, result)


def validate_task(
    task: dict[str, Any],
    *,
    root: Path | None = None,
    allow_software_prefix: bool = False,
) -> dict[str, Any]:
    from benchmarks.toy_audit import api_model_misgan_v2
    from .taskrecipes import ADAPTABLE_FIELDS

    if not isinstance(task, dict) or task.get("adapter") != "public_api_misgan_v2":
        raise ValueError("misgan_v2 validator requires adapter == 'public_api_misgan_v2'")
    case = definition(task)
    execution, evaluation = task["execution"], task["evaluation"]
    is_prefix = allow_software_prefix and str(task.get("id", "")).endswith("-software-prefix")

    if execution.get("execution_path") != "public_components":
        raise ValueError("MisGAN v2 task requires execution_path == 'public_components'")
    if execution.get("initializer") != "deterministic_orthogonal":
        raise ValueError("MisGAN v2 task requires deterministic_orthogonal initialization")
    if not recipe_owned_prior(task):
        raise ValueError("MisGAN v2 task requires prior_contract == 'recipe_owned_v1'")
    if execution.get("prior_lr_policy") != "recipe_owned":
        raise ValueError("MisGAN v2 task requires execution.prior_lr_policy == 'recipe_owned'")
    steps = execution.get("steps")
    if type(steps) is not int or steps < 1 or (not is_prefix and steps != case["default_steps"]):
        raise ValueError("MisGAN v2 task update budget differs from its executable case")
    if execution.get("execution_contract") != api_model_misgan_v2.VERSION:
        raise ValueError("MisGAN v2 execution_contract differs from frozen provider version")

    host = execution["host_definition"]
    if host != case["host_definition"]:
        raise ValueError("MisGAN v2 host_definition differs from the executable definition")
    resources = host["resources"]
    if resources != api_model_misgan_v2.RESOURCES:
        raise ValueError("MisGAN v2 prior capacity differs from the executable host")
    fields = execution.get("recipe_fields")
    if not isinstance(fields, dict) or not fields or set(fields) - (ADAPTABLE_FIELDS - {"prior_reg"}):
        raise ValueError("MisGAN v2 task may adapt only declared objectives; prior policy belongs to the recipe")

    if evaluation.get("thresholds") != case["forge_thresholds"]:
        raise ValueError("MisGAN v2 task bounds differ from its executable scorer")
    obs_count = evaluation.get("observations")
    min_stable = evaluation.get("minimum_stable_checks")
    eval_samples = evaluation.get("eval_samples")
    if (
        type(obs_count) is not int
        or obs_count < 1
        or (not is_prefix and obs_count != 24)
        or type(min_stable) is not int
        or min_stable != int(case["terminal_observations"])
        or type(eval_samples) is not int
        or eval_samples < 1
        or (not is_prefix and eval_samples != case["eval_samples"])
        or evaluation.get("kind") != "transfer_sustained"
        or evaluation.get("evaluator") != "experiments.forge.misgan_v2_adapter:test_verdict"
    ):
        raise ValueError(
            "MisGAN v2 task must retain full sample count, 24 observations, "
            "minimum_stable_checks=5, and misgan_v2_adapter:test_verdict"
        )
    if evaluation.get("scoring_weights") != "live":
        raise ValueError("MisGAN v2 scores actual live weights")
    if root is not None:
        for path, expected in evaluation.get("sources", {}).items():
            if file_hash(Path(root) / path) != expected:
                raise ValueError(f"MisGAN v2 source binding differs: {path}")

    _verify_oracle_controls()
    return case


def preflight(task: dict[str, Any], candidate: dict[str, Any], *, root: Path | None = None) -> list[str]:
    from benchmarks.toy_audit import api_model_misgan_v2

    try:
        is_prefix = str(task.get("id", "")).endswith("-software-prefix")
        case = validate_task(task, root=root, allow_software_prefix=is_prefix)
        context = task_formulation_context(candidate, task, {"seed": 0}, device="cpu", root=root)
        declared_prior_lr_mult = float(resolve_public_recipe(candidate).prior_lr_mult)
        if not math.isclose(float(context.recipe.prior_lr_mult), declared_prior_lr_mult, rel_tol=0.0, abs_tol=1e-12):
            raise CapabilityError([
                f"MisGAN v2 host overrode recipe prior_lr_mult ({declared_prior_lr_mult} -> "
                f"{context.recipe.prior_lr_mult})"
            ])
        api_model_misgan_v2.task_recipe(case, recipe=context.recipe)
    except (ValueError, KeyError, TypeError, OSError) as error:
        return error.blockers if isinstance(error, CapabilityError) else [str(error)]
    return []


def grade(task: dict[str, Any], evidence: dict[str, Any]) -> tuple[str, str] | None:
    try:
        validate_task(task)
    except (ValueError, TypeError, KeyError) as error:
        return "INVALID", str(error)

    expected_contract = _contract_payload(task)
    observed = evidence.get("misgan_v2_contract")
    if not isinstance(observed, dict):
        return "INCOMPLETE", "missing observed misgan_v2 execution contract"
    if observed != expected_contract:
        return "INVALID", "observed misgan_v2 contract differs from the frozen task"

    gif = evidence.get("actual_training_gif")
    if not isinstance(gif, dict) or not isinstance(gif.get("sha256"), str) or not gif["sha256"]:
        return "INCOMPLETE", "missing actual-training GIF"
    return None


def _finite_tree(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(_finite_tree(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite_tree(v) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def run(
    request: dict[str, Any],
    task: dict[str, Any],
    output: Path,
    device: str,
    *,
    execution_limit: int | None = None,
) -> dict[str, Any]:
    from benchmarks.toy_audit import api_contract, api_model_misgan_v2, api_run
    from benchmarks.toy_audit.reproducibility import reproducible_execution
    from .adapters import _event
    from .mechanisms import MechanismAudit, mechanism_blockers

    is_prefix = str(task.get("id", "")).endswith("-software-prefix")
    case = validate_task(task, allow_software_prefix=is_prefix)
    if (request.get("protocol") or {}).get("seed", 0) != 0:
        raise CapabilityError(["MisGAN v2 comparisons use protocol seed 0"])

    @reproducible_execution
    def _execute(*, device: str) -> dict[str, Any]:
        context = task_formulation_context(request["candidate"], task, request.get("protocol"), device=device)
        declared_prior_lr_mult = float(resolve_public_recipe(request["candidate"]).prior_lr_mult)
        if not math.isclose(float(context.recipe.prior_lr_mult), declared_prior_lr_mult, rel_tol=0.0, abs_tol=1e-12):
            raise CapabilityError([
                f"MisGAN v2 host overrode recipe prior_lr_mult ({declared_prior_lr_mult} -> "
                f"{context.recipe.prior_lr_mult})"
            ])

        steps = int(task["execution"]["steps"] if execution_limit is None else execution_limit)
        obs_count = int(task["evaluation"].get("observations", 24))
        eval_samples = int(task["evaluation"].get("eval_samples", case["eval_samples"]))
        expected_steps = sorted({math.ceil(i * steps / obs_count) for i in range(1, obs_count + 1)})
        checkpoints = set(expected_steps)

        out_dir = Path(output)
        out_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()

        fixture = api_model_misgan_v2.build_case(
            case["id"],
            device=device,
            seed=0,
            max_steps=steps,
            recipe=context.recipe,
        )
        if fixture.recipe != context.recipe:
            raise CapabilityError(["MisGAN v2 fixture changed the injected candidate recipe"])
        prior = fixture.prior
        if float(prior.sigma) != float(torch.tensor(task["execution"]["prior"]["sigma"], dtype=prior.sigma.dtype)):
            raise CapabilityError(["MisGAN v2 fixture changed the task's absolute initial MoG width"])
        resources = task["execution"]["host_definition"]["resources"]
        if tuple(prior.z.shape) != (resources["num_particles"], resources["z_dim"]):
            raise CapabilityError(["MisGAN v2 fixture changed the task's initial prior capacity"])

        owners = {"generator": fixture.G, "prior": fixture.prior, "discriminator": fixture.D}
        initial_models = {role: state_digest(mod.state_dict()) for role, mod in owners.items()}
        audit = MechanismAudit(context.recipe, fixture.opt_d, [fixture.opt_g])
        counts = {"generator": 0, "encoder": 0, "prior": 0, "discriminator": 0}
        observed_finite = True
        optimizer_states: dict[int, tuple[tuple[int, int], ...]] = {}
        handles = []

        def _make_hook(roles: tuple[str, ...]):
            def _after(optimizer, _args, _kwargs):
                nonlocal observed_finite
                clock = tuple(
                    (id(p), int(values["step"]))
                    for p, values in optimizer.state.items()
                    if "step" in values
                )
                if optimizer_states.get(id(optimizer)) == clock:
                    return
                optimizer_states[id(optimizer)] = clock
                for role in roles:
                    mod = owners[role]
                    if any(p.grad is not None for p in mod.parameters()):
                        counts[role] += 1
                    observed_finite &= all(bool(torch.isfinite(p).all()) for p in mod.parameters())
                    observed_finite &= all(
                        bool(torch.isfinite(p.grad).all())
                        for p in mod.parameters()
                        if p.grad is not None
                    )
                if "discriminator" in roles:
                    audit.observe_penalty(fixture.penalty.last_stats)

            return _after

        handles.extend((
            fixture.opt_g.register_step_post_hook(_make_hook(("generator", "prior"))),
            fixture.opt_d.register_step_post_hook(_make_hook(("discriminator",))),
        ))

        rows: list[dict[str, Any]] = []
        frames: list[dict[str, Any]] = []
        unintended_rng = 0
        try:
            for step in range(1, steps + 1):
                update = fixture.step()
                observed_finite = observed_finite and _finite_tree(update)
                if not observed_finite:
                    raise FloatingPointError("nonfinite MisGAN v2 public-component update")
                if step not in checkpoints:
                    continue
                state_before = state_digest(fixture.state_dict())
                global_before = torch.get_rng_state().clone()
                cuda_before = (
                    torch.cuda.get_rng_state(fixture.device).clone()
                    if fixture.device.type == "cuda"
                    else None
                )
                raw_obs = fixture.observe(n=eval_samples, seed=10000)
                obs = api_contract.validate_observation(raw_obs)
                if state_digest(fixture.state_dict()) != state_before:
                    unintended_rng += 1
                if not torch.equal(global_before, torch.get_rng_state()):
                    unintended_rng += 1
                if cuda_before is not None and not torch.equal(cuda_before, torch.cuda.get_rng_state(fixture.device)):
                    unintended_rng += 1
                metrics = {
                    k: int(v) if type(v) is bool else v
                    for k, v in obs["metrics"].items()
                }
                rows.append({"step": step, **metrics})
                frames.append({
                    "step": step,
                    "passed": obs["passed"],
                    "failed_bounds": list(obs["failed_bounds"]),
                    "metrics": dict(metrics),
                    "views": obs["views"],
                })
                _event(
                    "observation",
                    task=task["id"],
                    step=step,
                    metrics=metrics,
                    metric_passed=obs["passed"],
                    failed_bounds=obs["failed_bounds"],
                )
        finally:
            for handle in handles:
                handle.remove()

        min_stable = int(task["evaluation"].get("minimum_stable_checks", 5))
        passed_gif = (
            len(frames) == obs_count
            and len(frames) >= min_stable
            and all(f["passed"] for f in frames[-min_stable:])
        )
        gif_path = out_dir / "goal.gif"
        api_run.render_gif(
            {
                "id": task["id"],
                "goal": task.get("description") or case["goal"],
                "default_steps": steps,
            },
            frames,
            gif_path,
            full_budget=(steps == case["default_steps"] and len(frames) == obs_count),
            requested_steps=steps,
            final_verdict="PASS" if passed_gif else "FAIL",
        )
        gif_receipt = {"path": str(gif_path.resolve()), "sha256": file_hash(gif_path), "frames": len(frames)}

        state = fixture.state_dict()
        observed_finite &= _finite_tree(state)
        mech_receipt = audit.receipt()
        expected_mechanisms = task["evaluation"].get("guards", {}).get("mechanism_exercised", False)
        guards = {
            "all_finite": observed_finite,
            "optimizer_updates": counts,
            "unintended_rng_deviations": unintended_rng,
            "hooks_exercised": not mechanism_blockers(mech_receipt) if expected_mechanisms else True,
            "mechanism_audit": mech_receipt,
        }
        evidence: dict[str, Any] = {
            "observations": rows,
            "live": rows[-1] if rows else {},
            "guards": guards,
            "initial_models": initial_models,
            "prior_policy": prior_policy_receipt(context.recipe, fixture.prior),
            "misgan_v2_contract": _contract_payload(task),
            "observed_prior_lr_mult": float(context.recipe.prior_lr_mult),
            "batch_sequence_sha256": fixture.batch_sequence_sha256,
            "actual_training_gif": gif_receipt,
            "scoring_weights": "live",
            **executed_receipt(MODEL_TOY_CLEAN, eval_output_noise="clean"),
        }
        state_root = out_dir / "provenance"
        state_root.mkdir(parents=True, exist_ok=True)
        state_file = state_root / "provenance-state.pt"
        torch.save(state, state_file)
        stream_states = state.get("streams", {})
        if isinstance(stream_states, dict) and "states" in stream_states and isinstance(stream_states["states"], dict):
            stream_states = stream_states["states"]
        evidence["provenance_checkpoint"] = {
            "schema_version": 1,
            "purpose": "provenance_only",
            "prerequisite_eligible": False,
            "artifact_root": str(state_root.resolve()),
            "path": state_file.name,
            "artifact_manifest": manifest_artifacts(state_root),
            "sha256": file_hash(state_file),
            "bytes": state_file.stat().st_size,
            "state_sha256": state_digest(state),
            "completed_steps": fixture.completed_steps,
            "state_owner": "complete provider model/optimizer/policy/RNG checkpoint",
            "named_stream_keys": sorted(stream_states) if isinstance(stream_states, dict) else [],
            "named_stream_state_sha256": (
                {key: state_digest(value) for key, value in sorted(stream_states.items())}
                if isinstance(stream_states, dict)
                else {}
            ),
            "optimizer_updates_added": 0,
            "sampling_draws_added": 0,
        }
        is_full = (not is_prefix) and (steps == case["default_steps"]) and (len(rows) == 24)
        receipt = {
            **context.receipt(),
            "api_components": list(fixture.api_components),
            "evidence": evidence,
            "cost": {
                "completed_steps": fixture.completed_steps,
                "optimizer_updates": counts,
                "adapter_loop_seconds": time.monotonic() - started,
            },
            "scope": "ordinary_full_task" if is_full else "integration_demo_only",
            "declared_task_updates": int(task["execution"]["steps"]),
            "execution_limit": steps,
        }
        atomic_json(out_dir / "adapter-receipt.json", receipt)
        return receipt

    return _execute(device=device)
