"""Compare live critic derivatives at corresponding physical points under a change of units."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import time

import torch

from benchmarks.toy_audit.api_four_laws_4 import ScaledOutputGenerator, sample_scaled_stationary_target
from lib.toy_models import SimpleMLPDiscriminator
from .api import task_formulation_context
from .contracts import atomic_json, file_hash
from .state import state_digest

TASK = "cap_paired_scale_critic"
SCALES = (1.0, 8.0)
THRESHOLDS = [
    ["min_arm_median_scaled_slope", ">=", 0.05],
    ["max_arm_p99_scaled_slope", "<=", 4.0],
    ["p90_paired_log2_slope_error", "<=", 1.0],
    ["max_abs_mean_logit", "<=", 0.5],
    ["paired_mean_logit_gap", "<=", 0.25],
]


SOURCES = {"experiments/forge/paired_scale_critic.py", "benchmarks/toy_audit/api_four_laws_4.py", "lib/toy_models.py"}
EXPECTED_CONTROLS = {
    "unit_change": [], "one_arm_gain": ["p90_paired_log2_slope_error"],
    "one_arm_offset": ["max_abs_mean_logit", "paired_mean_logit_gap"],
    "dead": ["min_arm_median_scaled_slope", "p90_paired_log2_slope_error"],
}


def probe_grid(device):
    axis = torch.linspace(-2.0, 2.0, 17, device=device)
    return torch.cartesian_prod(axis, axis)


def critic_field(critic, unit_points, scale):
    """The host critic is pointwise. Differentiate in physical coordinates before rescaling."""
    with torch.enable_grad():
        x = (unit_points * scale).detach().requires_grad_(True)
        logits = critic(x).reshape(-1)
        if logits.shape != (len(x),):
            raise ValueError("one logit per grid point required")
        gradient, = torch.autograd.grad(logits.sum(), x)
    return (scale * gradient.norm(dim=1)).detach(), logits.detach()


def paired_metrics(fields):
    (low_slope, low_logits), (high_slope, high_logits) = fields
    # The floor defines the log solely at zero. Both zero fields fail the independent slope floor.
    log_error = (low_slope.clamp_min(1e-8).log2() - high_slope.clamp_min(1e-8).log2()).abs()
    low_med, high_med = (float(x.median()) for x in (low_slope, high_slope))
    low_p99, high_p99 = (float(x.quantile(.99)) for x in (low_slope, high_slope))
    low_gauge, high_gauge = (float(x.mean()) for x in (low_logits, high_logits))
    return {
        "min_arm_median_scaled_slope": min(low_med, high_med),
        "max_arm_p99_scaled_slope": max(low_p99, high_p99),
        "p90_paired_log2_slope_error": float(log_error.quantile(.9)),
        "max_abs_mean_logit": max(abs(low_gauge), abs(high_gauge)),
        "paired_mean_logit_gap": abs(low_gauge - high_gauge),
        "low_median_scaled_slope": low_med, "high_median_scaled_slope": high_med,
        "low_p99_scaled_slope": low_p99, "high_p99_scaled_slope": high_p99,
        "low_mean_logit": low_gauge, "high_mean_logit": high_gauge,
    }


def failed_bounds(metrics):
    return [name for name, op, bound in THRESHOLDS if not math.isfinite(metrics[name]) or
            not (metrics[name] >= bound if op == ">=" else metrics[name] <= bound)]


def oracle_controls():
    points = probe_grid("cpu")
    low = critic_field(lambda x: x[:, 0], points, SCALES[0])
    controls = {}
    for name, gain, offset in (("unit_change", 1., 0.), ("one_arm_gain", 4., 0.),
                               ("one_arm_offset", 1., 2.), ("dead", 0., 0.)):
        def high_critic(x):
            return gain * x[:, 0] / SCALES[1] + offset
        high = critic_field(high_critic, points, SCALES[1])
        controls[name] = failed_bounds(paired_metrics((low, high)))
    return controls


def validate_task(task, root=None):
    execution, evaluation = task["execution"], task["evaluation"]
    if (task["adapter"] != "paired_scale_critic" or execution["host"] != TASK
            or evaluation["kind"] != TASK or execution["initializer"] != "deterministic_orthogonal"
            or execution["prior_contract"] != "recipe_owned_v1" or execution["execution_path"] != "public_trainer"
            or evaluation["scoring_weights"] != "live" or evaluation["eval_output_noise"] != "clean"
            or evaluation["sampling_law"] != "public_prior_without_output_noise"
            or evaluation["thresholds"] != THRESHOLDS):
        raise ValueError("paired-scale task differs from its implemented host, gate or serving law")
    host = execution["host_definition"]
    if tuple(host["scales"]) != SCALES or host["resources"] != execution["resources"]:
        raise ValueError("paired-scale arms require factors 1 and 8 with common declared resources")
    if (execution["steps"] != 96 or execution["prior"] != {"kind": "mog", "sigma": 0.08, "standardize": False}
            or execution["resources"] != {"batch_size": 32, "num_particles": 64, "z_dim": 4}
            or (host["layers"], host["hidden"]) != (2, 32) or evaluation["eval_samples"] != 256
            or (evaluation["observations"], evaluation["minimum_stable_checks"]) != (8, 3)
            or evaluation["guards"] != {"finite_state": True, "optimizer_roles": ["generator", "discriminator", "prior"],
                                        "exact_optimizer_updates": True, "mechanism_exercised": True, "rng_isolation": True}
            or set(evaluation["sources"]) != SOURCES):
        raise ValueError("paired-scale resources, source bindings or scoring protocol differ")
    if root is not None:
        for path, digest in evaluation["sources"].items():
            if file_hash(Path(root) / path) != digest:
                raise ValueError(f"paired-scale source differs: {path}")


def preflight(task, candidate, *, root=None):
    try:
        validate_task(task, root)
        context = task_formulation_context(candidate, task, {"seed": 0}, root=root)
        if context.recipe.serve_average:
            return ["paired-scale critic compares live networks and requires live generator samples"]
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return [str(exc)]
    return []


class ArmGenerator(ScaledOutputGenerator):
    """Record the physical unit in every checkpoint and reject restoring into the other arm."""

    def get_extra_state(self):
        return {"coordinate_scale": self.output_scale}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("checkpoint generator coordinate scale mismatch")


def make_arm(request, task, output, device, scale):
    from .adapters import _Run
    # Separate contexts derived from the same protocol seed couple every named stream by role.
    ctx = task_formulation_context(request["candidate"], task, request["protocol"], device=device)
    host = task["execution"]["host_definition"]
    gen = ctx.construct(lambda: ArmGenerator(
        z_dim=ctx.recipe.z_dim, hidden=host["hidden"], layers=host["layers"],
        out_dim=2, output_scale=scale), component="generator").to(device)
    disc = ctx.construct(lambda: SimpleMLPDiscriminator(
        2, host["hidden"], host["layers"], fourier=0), component="discriminator").to(device)
    trainer = ctx.build_trainer(gen, disc, max_steps=task["execution"]["steps"])
    return _Run(ctx, trainer, output, task)


def training_batch(arm, scale):
    stream = arm.context.streams.generator("data", component="target", purpose="training", device="cpu")
    unit = sample_scaled_stationary_target(arm.context.recipe.batch_size, stream, scale=1.)
    return unit, (unit * scale).to(arm.context.device)


def sample_distance(samples, scale):
    centers = samples.new_tensor([[-1.5, -1.5], [-1.5, 1.5], [1.5, -1.5], [1.5, 1.5]])
    return float(torch.cdist(samples / scale, centers).amin(dim=1).mean())


def measure(arm, scale, grid, count, *, damage=False):
    def observe():
        samples = arm.sample(count).detach()
        field = critic_field(arm.trainer.D, grid, scale)
        # Re-evaluate the actual critic with its output gain removed. Reuse the exact generated tensor.
        damaged = critic_field(lambda x: 0. * arm.trainer.D(x), grid, scale) if damage else None
        return field, samples, damaged
    return arm.evaluate(observe)


def goal_views(fields):
    views = []
    for index, title in enumerate(("Scaled slope at corresponding points", "Logit at corresponding points")):
        low, high = [f[index].cpu() for f in fields]
        views.append({"kind": "scatter", "title": title, "xlabel": "unit-scale critic", "ylabel": "8x-scale critic",
                      "target": torch.stack((low, low), 1), "samples": torch.stack((low, high), 1),
                      "caption": "Diagonal shows exact agreement. Each point is one shared grid location."})
    return views


def run(request, task, output, device):
    from .adapters import _checkpoints, _event
    from .capability_probe_adapter import _render_training_gif

    validate_task(task)
    if request["protocol"].get("seed") != 0:
        raise ValueError("paired-scale diagnostic requires protocol seed 0")
    controls = oracle_controls()
    if controls != EXPECTED_CONTROLS:
        raise ValueError("paired-scale derivative or gauge control did not distinguish the predeclared damage")
    output = Path(output)
    started = time.monotonic()
    arms = [make_arm(request, task, output / name, device, s) for name, s in zip(("unit", "scaled"), SCALES)]
    if any(arm.context.recipe.serve_average for arm in arms):
        raise ValueError("paired-scale diagnostic requires live serving")
    initial = [{role: state_digest(dict(model.named_parameters())) for role, model in
                (("generator", arm.trainer.G), ("discriminator", arm.trainer.D), ("prior", arm.trainer.prior))}
               for arm in arms]
    if initial[0] != initial[1]:
        raise RuntimeError("matched initialization differs between arms")
    checkpoints = set(_checkpoints(task))
    steps = task["execution"]["steps"]
    batch_hash = hashlib.sha256()
    grid = probe_grid(device)
    initial_metrics = paired_metrics([critic_field(arm.trainer.D, grid, s) for arm, s in zip(arms, SCALES)])
    frames, observations = [], []
    for step in range(1, steps + 1):
        batches = [training_batch(arm, s) for arm, s in zip(arms, SCALES)]
        if not torch.equal(batches[0][0], batches[1][0]):
            raise RuntimeError("paired target batches differ before the unit change")
        batch_hash.update(batches[0][0].numpy().tobytes())
        for arm, (_, batch) in zip(arms, batches):
            arm.step(batch)
        if step not in checkpoints:
            continue
        low, high = [measure(arm, s, grid, task["evaluation"]["eval_samples"], damage=(s == SCALES[1] and step == steps))
                     for arm, s in zip(arms, SCALES)]
        fields = (low[0], high[0])
        metrics = paired_metrics(fields)
        metrics.update(low_sample_center_distance=sample_distance(low[1], SCALES[0]),
                       high_sample_center_distance=sample_distance(high[1], SCALES[1]))
        failures = failed_bounds(metrics)
        observations.append({"step": step, **metrics})
        frames.append({"step": step, "passed": not failures, "failed_bounds": failures,
                       "metrics": metrics, "views": goal_views(fields)})
        _event("observation", task=TASK, step=step, metrics=metrics, failed_bounds=failures)
    damaged = paired_metrics((low[0], high[2]))
    damage = {"high_sample_sha256": state_digest(high[1]), "high_sample_center_distance": sample_distance(high[1], SCALES[1]),
              "high_median_scaled_slope": damaged["high_median_scaled_slope"], "failed_bounds": failed_bounds(damaged)}
    common = {"scoring_weights": "live", "observations": observations, "live": observations[-1]}
    receipts = [arm.receipt(common, save_state=False) for arm in arms]
    primary, scaled = receipts
    evidence = primary["evidence"]
    evidence.update(actual_training_gif=_render_training_gif(task, frames, output), oracle_controls=controls,
                    trained_gain_control=damage, scales=list(SCALES), batch_sequence_sha256=batch_hash.hexdigest(),
                    scaled_arm={k: scaled["evidence"][k] for k in
                                ("guards", "prior_policy", "executed_scoring_weights", "provenance_checkpoint")},
                    scaled_sample_sha256=state_digest(high[1]), initial_parameters_by_arm=initial,
                    step_zero_critic_metrics=initial_metrics,
                    final_rng_positions_equal=(arms[0].context.streams.audit() == arms[1].context.streams.audit()))
    primary["cost"]["arm_optimizer_updates"] = {name: rc["cost"]["optimizer_updates"]
                                                for name, rc in zip(("unit", "scaled"), receipts)}
    primary["cost"]["phase_timing"] = {"method": "exclusive_synchronized_wall_time", "coverage": "partial_adapter",
        "phases": {phase: {key: sum(rc["cost"]["phase_timing"]["phases"][phase][key] for rc in receipts)
                           for key in ("seconds", "calls")} for phase in ("training_updates", "evaluation", "sampling")},
        "measured_seconds": sum(rc["cost"]["phase_timing"]["measured_seconds"] for rc in receipts),
        "scope": "Both arm updates and individual measurements; paired reductions and GIF rendering excluded."}
    primary["cost"]["adapter_loop_seconds"] = time.monotonic() - started
    atomic_json(output / "adapter-receipt.json", primary)
    return primary


def grade(task, evidence):
    from .adapters import _checkpoints
    from .views import _guards
    validate_task(task)
    if evidence.get("scales") != list(SCALES):
        return "INCOMPLETE", "both scale arms required"
    aux = evidence.get("scaled_arm", {})
    if (not aux.get("provenance_checkpoint") or not evidence.get("provenance_checkpoint")
            or not evidence.get("actual_training_gif", {}).get("sha256") or evidence.get("oracle_controls") != EXPECTED_CONTROLS):
        return "INCOMPLETE", "missing paired critic checkpoint or training GIF"
    if aux.get("executed_scoring_weights") != "live" or evidence.get("executed_scoring_weights") != "live":
        return "INVALID", "paired-scale probe requires two observed live-arm samplers"
    if (len(evidence.get("initial_parameters_by_arm", [])) != 2
            or evidence["initial_parameters_by_arm"][0] != evidence["initial_parameters_by_arm"][1]):
        return "INVALID", "paired arms must have matched initial parameters"
    if aux.get("prior_policy") != evidence.get("prior_policy"):
        return "INVALID", "paired arms must use the same recipe-owned prior"
    guard = _guards(task, aux)
    if guard:
        return guard["status"], ", ".join(guard["reasons"])
    points = evidence.get("observations", [])
    if not isinstance(points, list) or any(not isinstance(p, dict) for p in points) or [p.get("step") for p in points] != _checkpoints(task) or evidence.get("live") != points[-1]:
        return "INCOMPLETE", "complete paired critic observation schedule required"
    damage = evidence.get("trained_gain_control", {})
    if (damage.get("high_median_scaled_slope") != 0. or not evidence.get("scaled_sample_sha256")
            or "min_arm_median_scaled_slope" not in damage.get("failed_bounds", [])
            or damage.get("high_sample_sha256") != evidence.get("scaled_sample_sha256")
            or damage.get("high_sample_center_distance") != points[-1].get("high_sample_center_distance")):
        return "INVALID", "critic gain control must fail on the same generated sample panel"
    return None
