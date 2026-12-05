"""Forge registration of a bounded, optimizer-component-only two-loss measurement."""
from __future__ import annotations

import math
import pickle
from pathlib import Path

import torch
from torch.nn import functional as F
from particlegan import Recipe

from benchmarks.toy_audit import pareto_conflict as probe
from .api import task_formulation_context
from .contracts import canonical, file_hash
from .sampling import PARAMETER_MEASUREMENT, executed_receipt
from .state import state_digest

TASK = "cap_pareto_conflict"
THRESHOLDS = [["min_margin_fraction", ">=", probe.MARGIN_GATE], ["min_finite_progress", ">=", probe.PROGRESS_GATE]]
SOURCES = {"benchmarks/toy_audit/pareto_conflict.py", "experiments/forge/pareto_conflict.py"}
HOST = {"component": "Recipe.make_generator_optimizer", "architecture": "Linear(2,1,bias=False)",
        "objective": "sum of two scaled softplus outputs on fixed unit inputs",
        "arms": {name: [cos, list(scales)] for name, (cos, scales) in probe.ARMS.items()}}
GUARDS = {"finite_state": True, "optimizer_roles": ["generator"],
          "exact_optimizer_updates": True, "rng_isolation": True}


def validate_task(task):
    resources = {"cpu_threads": 1, "gpus": 0, "gpu_memory_mb": 0, "timeout_seconds": 60, "allow_cpu": True}
    if task.get("resources") != resources:
        raise ValueError("Pareto diagnostic requires a single CPU thread and zero GPUs")
    _validate_measurement(task)


def _validate_measurement(task):
    ex, ev = task["execution"], task["evaluation"]
    if (task["id"] != TASK or task["adapter"] != TASK or ex["host"] != TASK
            or ex.get("host_definition") != HOST or ex["steps"] != probe.STEPS
            or ex.get("initializer") != "deterministic_orthogonal"
            or ex.get("execution_path") != "public_components" or ex.get("prior_applicability") != "not_sampled"
            or ex.get("prior_contract") != "recipe_owned_v1" or ex.get("produces_state") is not False
            or ev["kind"] != TASK or ev.get("scoring_weights") != "live"
            or ev.get("sampling_law") != PARAMETER_MEASUREMENT or ev.get("eval_output_noise") != "not_applied_to_measurement"
            or ev.get("observations") != probe.STEPS or ev.get("minimum_stable_checks") != probe.STEPS
            or ev.get("thresholds") != THRESHOLDS or ev.get("guards") != GUARDS or set(ev.get("sources", {})) != SOURCES):
        raise ValueError("Pareto task differs from its frozen component, geometry, sampling law or gates")


def preflight(task, candidate, *, root=None):
    try:
        validate_task(task)
        ctx = task_formulation_context(candidate, task, {"seed": 0}, device="cpu", root=root)
        if ctx.recipe.optimizer_family not in {"adam", "dualnorm"}:
            return ["this component host supports Adam and DualNorm generator optimizer factories"]
    except (KeyError, TypeError, ValueError) as error:
        return [str(error)]
    return []


def observations(rows):
    points = []
    worst_gate_ratio = float("inf")
    for index in range(probe.STEPS):
        eligible = [rows[name][index] for name in ("scale_1_4", "scale_4_1")]
        margin = min(row["fraction_of_attainable_margin"] for row in eligible)
        progress = min(min(row["finite_decrease_per_gradient_norm"]) for row in eligible)
        worst_gate_ratio = min(worst_gate_ratio, margin / probe.MARGIN_GATE, progress / probe.PROGRESS_GATE)
        points.append({"step": index + 1, "min_margin_fraction": margin, "min_finite_progress": progress,
                       "worst_gate_ratio_to_date": worst_gate_ratio})
    return points


def run(request, task, output, device):
    validate_task(task)
    if str(device) != "cpu" or request["protocol"]["seed"] != 0:
        raise ValueError("component experiment requires CPU and protocol seed 0")
    ctx = task_formulation_context(request["candidate"], task, request["protocol"], device=device)
    if ctx.recipe.optimizer_family not in {"adam", "dualnorm"}:
        raise ValueError("unsupported optimizer component")
    rows, arms, _, elapsed, controls = probe.experiment(ctx.recipe, Path(output))
    points = observations(rows)
    receipt = {"stage": "generator_optimizer_component", "prior_applicability": "not_sampled",
               "actual_training_gif": {"sha256": file_hash(Path(output) / "goal.gif"), "frames": probe.STEPS},
               "arms": arms, "arm_steps": rows, "controls": controls,
               "observations": points, "live": points[-1], "scoring_weights": "live", "executed_scoring_weights": "live",
               "guards": {"all_finite": True, "unintended_rng_deviations": 0,
                          "optimizer_updates": {"generator": arms["scale_1_4"]["optimizer_updates"]}},
               **executed_receipt(PARAMETER_MEASUREMENT, eval_output_noise="not_applied_to_measurement")}
    return {"evidence": receipt, "applied": ctx.receipt(), "execution_path": ctx.execution_path,
            "cost": {"completed_steps": probe.STEPS, "adapter_loop_seconds": elapsed,
                     "optimizer_updates": {"generator": sum(arm["optimizer_updates"] for arm in arms.values())}}}


def _check_artifacts(directory, evidence, recipe):
    """Use only the evaluator-owned attempt directory and the frozen arm filenames."""
    directory = Path(directory)
    gif = directory / "goal.gif"
    if not gif.is_file():
        return "INCOMPLETE", "actual-training GIF missing from attempt"
    if file_hash(gif) != evidence["actual_training_gif"]["sha256"]:
        return "INVALID", "actual-training GIF bytes differ from reported digest"
    for name in probe.ARMS:
        path = directory / (name + ".pt")
        arm = evidence["arms"][name]
        if not path.is_file():
            return "INCOMPLETE", f"{name} checkpoint missing from attempt"
        if file_hash(path) != arm["checkpoint_file_sha256"]:
            return "INVALID", f"{name} checkpoint bytes differ from reported digest"
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except (ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
            return "INVALID", f"{name} checkpoint cannot be read: {exc}"
        final = torch.tensor(evidence["arm_steps"][name][-1]["weight_after"]).view(1, 2)
        if (state_digest(state) != arm["final_state_sha256"] or state.get("arm") != name
                or state.get("steps") != probe.STEPS or canonical(state["recipe"]) != recipe
                or not torch.equal(state["model"]["weight"], final)):
            return "INVALID", f"{name} checkpoint contradicts the reported state or final parameters"
    return None


def grade(task, evidence, applied, witnessed, *, artifact_dir=None):
    """Check provenance and derive the gates from both eligible arms."""
    from .views import _digest

    # Admission owns resource requests. Historical CPU measurements retain their frozen allocation card.
    _validate_measurement(task)
    rows, arms = evidence.get("arm_steps", {}), evidence.get("arms", {})
    gif = evidence.get("actual_training_gif") or {}
    if (evidence.get("executed_scoring_weights") != "live" or evidence.get("stage") != "generator_optimizer_component"
            or evidence.get("prior_applicability") != "not_sampled" or set(rows) != set(probe.ARMS)
            or set(arms) != set(probe.ARMS) or gif.get("frames") != probe.STEPS or "sha256" not in gif):
        return "INCOMPLETE", "component identity, training GIF and all three arms required"
    if not _digest(gif["sha256"]):
        return "INVALID", "training GIF requires a SHA-256 digest"
    if not isinstance(applied, dict) or not applied.get("recipe"):
        return "INCOMPLETE", "applied generator optimizer recipe required"
    serialized = canonical(applied["recipe"])
    recipe = Recipe.from_dict(applied["recipe"])
    if (applied.get("execution_path") != "public_components" or serialized != canonical(recipe.to_dict())
            or (witnessed is not None and (serialized != canonical(witnessed["resolved_recipe"])
                                             or witnessed["compute"]["backend"] != "cpu"
                                             or witnessed["compute"]["threads"] != 1))
            or recipe.optimizer_family not in {"adam", "dualnorm"}):
        return "INVALID", "applied recipe differs from the public component contract"
    expected_model, _ = probe.initialize()
    initial_digest = state_digest(expected_model.state_dict())
    expected_class = type(recipe.make_generator_optimizer(expected_model)).__name__
    if evidence.get("controls") != probe.controls():
        return "INVALID", "semantic controls differ from measured geometry"
    for name, (cosine, scales) in probe.ARMS.items():
        arm = arms[name]
        identity_fields = ("initial_weight_state_sha256", "checkpoint_file_sha256", "final_state_sha256")
        if (any(field not in arm for field in (*identity_fields, "optimizer_class"))
                or [point.get("step") for point in rows[name]] != list(range(1, probe.STEPS + 1))
                or arm.get("optimizer_updates") != probe.STEPS):
            return "INCOMPLETE", "eight optimizer updates, optimizer identity and checkpoint digests required"
        if (not all(_digest(arm[field]) for field in identity_fields)
                or arm["initial_weight_state_sha256"] != initial_digest
                or arm["optimizer_class"] != expected_class):
            return "INVALID", "checkpoint identity, initialization or optimizer class contradicts the component contract"
        inputs = probe.features(cosine)
        scale = torch.tensor(scales)
        previous = None
        for point in rows[name]:
            before, after = (torch.tensor(point[key], dtype=torch.float32) for key in ("weight_before", "weight_after"))
            if before.shape != (2,) or after.shape != (2,) or (previous is not None and not torch.equal(before, previous)):
                return "INVALID", "actual two-coordinate updates must be continuous"
            if previous is None and not torch.equal(before, expected_model.weight.detach().flatten()):
                return "INVALID", "recorded weights differ from the deterministic initialization"
            previous = after
            # Autograd on the actual host uses softplus_backward; evaluate it again from recorded weights.
            model = before.detach().requires_grad_(True)
            losses = scale * F.softplus(F.linear(inputs, model.view(1, 2)).flatten())
            actual_after = scale * F.softplus(F.linear(inputs, after.view(1, 2)).flatten())
            gradients = torch.stack([torch.autograd.grad(loss, model, retain_graph=True)[0] for loss in losses]).double()
            restored = probe.score_step(before, after, gradients, losses.detach(), actual_after.detach())
            if (any(point.get(key) != val for key, val in restored.items())
                    or point["losses_before"] != losses.detach().tolist() or point["losses_after"] != actual_after.tolist()):
                return "INVALID", "reported progress differs from re-evaluated live-parameter steps"

            if not math.isclose(point["gradient_cosine"], cosine, abs_tol=1e-6):
                return "INVALID", "observed normals do not match the declared arm"
            progress = point["finite_decrease_per_gradient_norm"]
            if len(progress) != 2 or not all(math.isfinite(x) for x in progress):
                return "INVALID", "both objective changes required"
            fraction = point["fraction_of_attainable_margin"]
            if cosine == -1:
                if fraction is not None or point["status"] != "INELIGIBLE" or point["attainable_unit_margin"] > 1e-12:
                    return "INVALID", "strict common descent is ineligible at exact opposition"
            elif not math.isfinite(fraction) or abs(point["attainable_unit_margin"] - .1) > 1e-6:
                return "INVALID", "eligible arms require measured finite margins at cosine −0.98"
        summary = probe.arm_summary(name, rows[name])
        if set(summary) - arm.keys():
            return "INCOMPLETE", "all reported arm summary fields are required"
        if canonical({field: arm[field] for field in summary}) != canonical(summary):
            return "INVALID", "arm summary differs from re-evaluated optimizer steps"
    points = observations(rows)
    if evidence.get("observations") != points or evidence.get("live") != points[-1]:
        return "INVALID", "reported gates differ from both eligible arms"
    if artifact_dir is not None:
        return _check_artifacts(artifact_dir, evidence, serialized)
    return None
