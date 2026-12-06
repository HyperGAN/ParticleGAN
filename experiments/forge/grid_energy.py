"""Forge adapter for physical board energy through confirmed 25-mode grid quality."""

import os
import subprocess
from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import torch

from benchmarks.toy_audit import grid_energy_quality as q
from benchmarks.toy_audit.api_aligned_laws_45 import sample_grid25_target
from lib.toy_models import SimpleMLPDiscriminator, SimpleMLPGenerator

from .adapters import _event, _Run, _save_observer_outputs
from .api import CapabilityError, task_formulation_context
from .contracts import atomic_json, file_hash, read_json, stable_hash
from .grid_energy_meter import BOARD, BoardCounter, Unavailable, audit
from .interpolation import _render_training_gif
from .state import state_digest

TASK = "grid25_energy_to_quality"
SPEED_TASK = "grid25_convergence_efficiency"
RESOURCES = {"num_particles": 256, "z_dim": 2, "batch_size": 128}
PRIOR = {"kind": "mog", "sigma": 0.05, "standardize": False}
HOST = {
    "target": "Equal-weight 5 by 5 grid, unit spacing 2, isotropic standard deviation 0.08",
    "hidden": 128,
    "layers": 3,
    "critic_fourier": 2,
    "hardware": BOARD,
}
THRESHOLDS = [
    ["sustained_quality", "==", 1],
    ["gross_joules_to_quality", "<=", q.CEILING],
]
SOURCES = (
    "experiments/forge/grid_energy.py",
    "experiments/forge/grid_energy_meter.py",
    "benchmarks/toy_audit/grid_energy_quality.py",
    "benchmarks/toy_audit/api_aligned_laws_45.py",
    "lib/toy_models.py",
)
GUARDS = {
    "finite_state": True,
    "optimizer_roles": ["generator", "discriminator", "prior"],
    "exact_optimizer_updates": True,
    "mechanism_exercised": True,
    "rng_isolation": True,
}


def validate_task(task, root=None):
    x, e = task["execution"], task["evaluation"]
    speed = task["id"] == SPEED_TASK
    thresholds = THRESHOLDS + ([["confirmation_step", "<=", 250]] if speed else [])
    if (
        task["id"] not in {TASK, SPEED_TASK}
        or task["adapter"] != TASK
        or e["kind"] != TASK
        or x["host"] != TASK
        or x["host_definition"] != HOST
        or x["resources"] != RESOURCES
        or x["prior"] != PRIOR
        or x["steps"] != q.STEPS
        or x["prior_contract"] != "recipe_owned_v1"
        or x["initializer"] != "deterministic_orthogonal"
        or x["execution_path"] != "public_trainer"
        or e["observations"] != q.CHECKS
        or e["minimum_stable_checks"] != q.STREAK
        or e["eval_samples"] != q.SAMPLES
        or e["thresholds"] != thresholds
        or e.get("secondary_thresholds") != ([["confirmation_step", "<=", 209]] if speed else None)
        or e["guards"] != GUARDS
        or e["scoring_weights"] != "live"
        or e["sampling_law"] != "public_prior_without_output_noise"
        or e["eval_output_noise"] != "clean"
        or task["resources"]["gpus"] != 1
        or task["resources"]["allow_cpu"]
    ):
        raise ValueError(
            "grid energy task differs from the frozen GPU training or meter contract"
        )
    if root is not None and e["sources"] != {
        p: file_hash(Path(root) / p) for p in SOURCES
    }:
        raise ValueError("grid energy measurement sources differ")


def context_for(request, task, device, root=None):
    validate_task(task, root)
    if request["protocol"].get("seed") != 0:
        raise CapabilityError(["requires protocol seed zero"])
    ctx = task_formulation_context(
        request["candidate"], task, request["protocol"], device=device, root=root
    )
    if ctx.recipe.serve_average or ctx.recipe.continuous_policy is not None:
        raise CapabilityError(["grid energy measures clean live weights"])
    return ctx


def preflight(task, candidate, *, root=None):
    try:
        context_for(
            {"candidate": candidate, "protocol": {"seed": 0}}, task, "cpu", root
        )
    except CapabilityError as exc:
        return exc.blockers
    except ValueError as exc:
        return [str(exc)]
    return []


def _counter(device):
    if torch.device(device).type != "cuda":
        raise Unavailable(
            "the physical cohort requires CUDA and a direct board counter"
        )
    cuda_id = str(torch.cuda.get_device_properties(device).uuid)
    uuid = cuda_id if cuda_id.startswith("GPU-") else "GPU-" + cuda_id
    counter = BoardCounter(uuid)
    counter.poll()
    return counter


def run(request, task, output_dir, device):
    output = Path(output_dir)
    try:
        counter = _counter(device)
        return trajectory(request, task, output, device, counter)
    except Unavailable as exc:
        return {
            "gate_status": "BLOCKED",
            "reason": str(exc),
            "evidence": {"device": str(device), "physical_grade_available": False},
        }


def trajectory(request, task, output, device, counter=None):
    """An absent counter is reserved for explicit CPU illustration and cannot receive a physical grade."""
    if counter is None and torch.device(device).type != "cpu":
        raise ValueError("unmetered illustration is a CPU-only cohort")
    ctx = context_for(request, task, device, Path(__file__).resolve().parents[2])
    gen = ctx.construct(
        lambda: SimpleMLPGenerator(z_dim=2, hidden_dim=128, n_hidden=3, out_dim=2),
        component="generator",
    ).to(ctx.device)
    critic = ctx.construct(
        lambda: SimpleMLPDiscriminator(in_dim=2, hidden_dim=128, n_hidden=3, fourier=2),
        component="discriminator",
    ).to(ctx.device)
    trainer = ctx.build_trainer(gen, critic, max_steps=q.STEPS)
    runner = _Run(ctx, trainer, output, task)
    initial = {
        name: state_digest(module.state_dict())
        for name, module in (
            ("generator", gen),
            ("critic", critic),
            ("prior", trainer.prior),
        )
    }
    data = ctx.streams.generator(
        "data", component="target", purpose="training", device="cpu"
    )
    evaluation = ctx.streams.generator("eval", component="live", purpose="samples")
    frames, curve, panels, ticks = [], [], [], []
    batches = sha256()
    meter = None
    if counter:
        driver = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
                "-i",
                counter.uuid,
            ],
            text=True,
        ).strip()
        torch.cuda.synchronize(device)
        counter.samples.clear()
        idle = counter.idle()
        start = counter.reading()
        meter = {
            "gpu_name": counter.device_name(),
            "gpu_uuid": counter.uuid,
            "cuda_uuid": counter.uuid,
            "backend": "nvmlDeviceGetTotalEnergyConsumption",
            "pid": os.getpid(),
            "pytorch": version("torch"),
            "cuda": torch.version.cuda,
            "driver": driver,
            "idle": idle,
            "start": start,
            "checkpoints": ticks,
            "occupancy": counter.samples,
        }
    with counter if counter else nullcontext():
        for step in range(1, q.STEPS + 1):
            batch = sample_grid25_target(RESOURCES["batch_size"], data)
            batches.update(batch.numpy().tobytes())
            runner.step(batch.to(ctx.device))
            if step not in q.SCHEDULE:
                continue
            samples = runner.evaluate(
                lambda: (
                    trainer.sample(
                        q.SAMPLES, ema=False, output_noise=False, generator=evaluation
                    )
                    .detach()
                    .cpu()
                )
            )
            metrics = q.quality(samples.numpy())
            if counter:
                torch.cuda.synchronize(device)
                ticks.append(dict(counter.reading(), step=step))
                if counter.error:
                    raise Unavailable(counter.error)
            curve.append(dict(metrics, step=step))
            panels.append(samples)
            _event("observation", step=step, task=task["id"], metrics=metrics)
    if counter:
        idle_w = audit(meter, q.SCHEDULE)
        summary = measured_metrics(task, curve, meter, idle_w)
        atomic_json(output / "meter.json", meter)
    else:
        summary = None
    for samples, point in zip(panels, curve):
        title = (
            "Clean live samples from the metered grid"
            if meter
            else "CPU quality diagnostic"
        )
        frames.append(
            {
                "step": point["step"],
                "metrics": {k: v for k, v in point.items() if k != "step"},
                "passed": q.passes(point),
                "failed_bounds": [] if q.passes(point) else ["grid quality"],
                "views": [
                    {
                        "kind": "scatter",
                        "title": title,
                        "target": q.CENTERS,
                        "samples": samples[:600],
                        "xlim": [-5, 5],
                        "ylim": [-5, 5],
                        "aspect": "equal",
                        "caption": f"{point['modes']}/25 modes, precision {point['hq']:.3f}, mass TV {point['mass_tv']:.3f}",
                    }
                ],
            }
        )
    # The caption states the scope; a pure quality GIF never certifies board energy.
    gif_task = dict(
        task, description="25-mode grid quality over training (live samples)"
    )
    evidence = {
        "scoring_weights": "live",
        "observations": curve,
        "live": summary or curve[-1],
        "initial": initial,
        "batch_sequence_sha256": batches.hexdigest(),
        "panels": _save_observer_outputs(
            output, "grid-samples.pt", panels, kind="clean_grid_draws"
        ),
        "actual_training_gif": _render_training_gif(gif_task, frames, output),
        "physical_grade_available": meter is not None,
        "controls": q.controls(),
        "meter_sha256": file_hash(output / "meter.json") if meter else None,
    }
    return runner.receipt(evidence)


def verify(task, result, evidence, candidate, artifact_dir):
    if artifact_dir is None or candidate is None:
        return (
            "INCOMPLETE",
            "frozen candidate and attempt artifacts are required to regrade physical energy",
        )
    applied = result.get("applied", result)
    expected = context_for(
        {"candidate": candidate, "protocol": {"seed": 0}}, task, "cpu"
    ).recipe.to_dict()
    if (
        stable_hash(applied["recipe"]) != stable_hash(expected)
        or evidence.get("executed_scoring_weights") != "live"
    ):
        return "INVALID", "selected recipe or executed live sampling differs"
    if evidence.get("physical_grade_available") is not True:
        return "BLOCKED", "physical cohort did not supply a counter"
    path = Path(artifact_dir)
    targets = {
        "grid-samples.pt": evidence["panels"]["sha256"],
        "meter.json": evidence["meter_sha256"],
        "goal.gif": evidence["actual_training_gif"]["sha256"],
        "provenance/provenance-state.pt": evidence["provenance_checkpoint"]["sha256"],
    }
    for name, digest in targets.items():
        if not (path / name).is_file():
            return "INCOMPLETE", f"missing attempt artifact {name}"
        if file_hash(path / name) != digest:
            return "INVALID", f"retained {name} differs from receipt"
    checkpoint = evidence["provenance_checkpoint"]
    state = torch.load(
        path / "provenance/provenance-state.pt", weights_only=True, map_location="cpu"
    )
    if not state["trainer"]["device"].startswith("cuda"):
        return "INVALID", "CPU-trained checkpoint cannot be paired with a GPU counter"
    if (
        state_digest(state) != checkpoint["state_sha256"]
        or state["recipe"] != expected
        or state["trainer"]["recipe"] != expected
        or state["trainer"]["completed_steps"] != q.STEPS
        or checkpoint["completed_steps"] != q.STEPS
        or state["initializer"] != "deterministic_orthogonal"
        or state["prior_contract"] != "recipe_owned_v1"
        or any(state["prior"].get(k) != v for k, v in PRIOR.items())
        or checkpoint["named_stream_state_sha256"]
        != {k: state_digest(v) for k, v in state["streams"]["states"].items()}
    ):
        return (
            "INVALID",
            "checkpoint recipe, backend, updates, prior, or consumed streams differ",
        )
    if (
        evidence["actual_training_gif"]["frames"] != q.CHECKS
        or evidence["controls"] != q.controls()
    ):
        return "INVALID", "scorer controls or training GIF incomplete"
    panels = torch.load(path / "grid-samples.pt", weights_only=True, map_location="cpu")
    if len(panels) != q.CHECKS:
        return "INCOMPLETE", "incomplete retained clean sample sequence"
    curve = [
        dict(q.quality(panel.numpy()), step=step)
        for step, panel in zip(q.SCHEDULE, panels)
    ]
    meter = read_json(path / "meter.json")
    observed = result["observed_contract"]
    compute = observed["compute"]
    if (
        stable_hash(observed["resolved_recipe"]) != stable_hash(expected)
        or observed["execution"] != task["execution"]
        or observed["evaluation"] != task["evaluation"]
        or observed["protocol"]["seed"] != 0
        or compute["backend"] != "cuda"
        or compute["model"] != meter["gpu_name"]
        or compute["driver"] != meter["driver"]
        or not compute["deterministic"]
        or compute["tf32"]
        or observed["runtime"]["packages"]["torch"] != meter["pytorch"]
    ):
        return (
            "INVALID",
            "executed recipe, protocol, hardware or runtime differs from the counter cohort",
        )
    idle_w = audit(meter, q.SCHEDULE)
    if (
        curve != evidence["observations"]
        or measured_metrics(task, curve, meter, idle_w) != evidence["live"]
    ):
        return (
            "INVALID",
            "replayed quality or counter reading differs from reported metrics",
        )
    return None


def measured_metrics(task, curve, meter, idle_w):
    metrics = q.result(curve, meter, idle_w)
    if task["id"] == SPEED_TASK:
        step = metrics["confirmation_step"]
        metrics.update(
            first_pass_step=next((p["step"] for p in curve if q.passes(p)), None),
            sustained_from_step=None,
            seconds_to_confirmation=None,
            terminal_quality=curve[-1],
        )
        if step is not None:
            index = q.SCHEDULE.index(step)
            metrics["sustained_from_step"] = curve[index - q.STREAK + 1]["step"]
            metrics["seconds_to_confirmation"] = (
                meter["checkpoints"][index]["seconds"] - meter["start"]["seconds"]
            )
    return metrics


def grade(task, evidence):
    from .views import _verdict

    observed = evidence["live"]
    cost = observed["gross_joules_to_quality"]
    passed = observed["sustained_quality"] == 1 and cost <= q.CEILING
    if task.get("id") == SPEED_TASK:
        step = observed["confirmation_step"]
        deadline = task["evaluation"]["thresholds"][-1][2]
        earliest = task["evaluation"]["secondary_thresholds"][0][2]
        on_time = passed and step <= deadline
        return _verdict(
            "PASS" if on_time else "FAIL",
            f"sustained grid quality by update {deadline} within the RTX A6000 energy budget",
            metrics={
                **observed,
                "energy_quality_pass": int(passed),
                "confirmed_by_250": int(on_time),
                "confirmed_by_209": int(passed and step <= earliest),
            },
        )
    return _verdict(
        "PASS" if passed else "FAIL",
        "quality and RTX A6000 gross joules at confirmation",
        metrics=observed,
    )
