"""Forge host and independent grading for ordered paths between learned arc endpoints."""
import hashlib
import re
from collections import deque
from pathlib import Path

from benchmarks.toy_audit import api_paired_arc as arc
from benchmarks.toy_audit.api_contract import validate_observation
from benchmarks.toy_audit.api_interpolation import (
    build_models_for_spec,
    sample_arc_target,
)

from .adapters import _checkpoints, _event, _host_receipt, _Run, _save_observer_outputs
from .api import CapabilityError, task_formulation_context
from .contracts import file_hash
from .interpolation import _render_training_gif
from .priors import prior_noise_sigma
from .sampling import PAIRED_ARC_CLEAN, executed_receipt
from .state import state_digest

OBSERVATIONS = 24
TERMINAL_CHECKS = 5
PRIOR = {"kind": "particle_cloud", "sigma": 0.0, "standardize": False,
         "exception_reason": "A zero-width table defines the endpoints of each queried latent chord."}
GUARDS = {"finite_state": True, "optimizer_roles": ["generator", "discriminator", "prior"],
          "exact_optimizer_updates": True, "mechanism_exercised": True, "rng_isolation": True}
SOURCES = ("benchmarks/toy_audit/api_paired_arc.py", "benchmarks/toy_audit/api_interpolation.py",
           "experiments/forge/paired_arc.py", "lib/toy_models.py")
CONTROLS = {"on_arc": True, "reversed_chart_orientation": True, "reflected_interiors": False,
            "permuted_pair_interiors": False, "reversed_interiors": False, "straight_chords": False,
            "snapped_endpoints": False, "identical_endpoints": False, "nonfinite_interior": False,
            "alternating_small_displacements": False}


def validate_task(task, *, root=None):
    execution, evaluation = task["execution"], task["evaluation"]
    host = arc.SPEC
    expected = {
        **executed_receipt(PAIRED_ARC_CLEAN, eval_output_noise="clean"),
        "kind": arc.TASK_ID, "scoring_weights": "live", "eval_samples": arc.PARTICLES,
        "observations": OBSERVATIONS, "minimum_stable_checks": TERMINAL_CHECKS,
        "thresholds": arc.THRESHOLDS, "guards": GUARDS,
    }
    if (task["id"] != arc.TASK_ID or task["adapter"] != "paired_arc" or execution["host"] != arc.TASK_ID
            or execution["host_definition"] != host or execution["resources"] != host["resources"]
            or execution["steps"] != host["steps"] or execution["prior"] != PRIOR
            or execution["prior_contract"] != "recipe_owned_v1" or execution["execution_path"] != "public_trainer"
            or execution["initializer"] != "deterministic_orthogonal"
            or any(evaluation.get(key) != value for key, value in expected.items())):
        raise ValueError("paired arc task differs from its frozen training or path evaluation contract")
    if root is not None and evaluation.get("sources") != {f: file_hash(Path(root) / f) for f in SOURCES}:
        raise ValueError("paired arc source binding differs")


def _context(request, task, device, root):
    validate_task(task, root=root)
    if request["protocol"].get("seed") != 0:
        raise CapabilityError(["paired arc requires protocol seed 0"])
    ctx = task_formulation_context(request["candidate"], task, request["protocol"], device=device, root=root)
    if (ctx.recipe.prior_code_law != "table" or ctx.prior_config.get("kind") != "particle_cloud"
            or prior_noise_sigma(ctx.prior_config) != 0 or ctx.recipe.serve_average
            or ctx.recipe.continuous_policy is not None):
        raise CapabilityError(["paired arc requires live weights, the exact particle table and deterministic latent queries"])
    return ctx


def _controls():
    rows = arc.controls()
    if (set(rows) != set(CONTROLS) or any(
        rows[name]["expected_pass"] is not expected or rows[name]["passed"] is not expected
        for name, expected in CONTROLS.items()
    )):
        raise ValueError("paired arc scorer violated a correspondence or coverage control")
    return {name: row["passed"] for name, row in rows.items()}


def preflight(task, candidate, *, root=None):
    try:
        _context({"candidate": candidate, "protocol": {"seed": 0}}, task, "cpu", root)
        _controls()
    except CapabilityError as error:
        return error.blockers
    except (ValueError, TypeError, KeyError, OSError) as error:
        return [str(error)]
    return []


def run(request, task, output_dir, device):
    ctx = _context(request, task, device, Path(__file__).resolve().parents[2])
    control_results = _controls()
    host = task["execution"]["host_definition"]
    steps = host["steps"]
    output = Path(output_dir)
    networks = [
        ctx.construct(lambda i=i: build_models_for_spec(host, z_dim=ctx.recipe.z_dim)[i], component=role).to(ctx.device)
        for i, role in enumerate(("generator", "discriminator"))
    ]
    trainer = ctx.build_trainer(*networks, max_steps=steps)
    host_receipt = _host_receipt(host, None, *networks)
    initial = {role: state_digest(module.state_dict()) for role, module in
               (("generator", trainer.G), ("discriminator", trainer.D), ("prior", trainer.prior))}
    runner = _Run(ctx, trainer, output, task, sampling_law=PAIRED_ARC_CLEAN)
    data = ctx.streams.generator("data", component="target", purpose="training", device="cpu")
    queries = ctx.streams.generator("eval", component="live", purpose="enumerated_samples")
    checkpoints = set(_checkpoints(task))
    batches = hashlib.sha256()
    frames, curve = [], []
    witnesses = deque(maxlen=TERMINAL_CHECKS)
    for step in range(1, steps + 1):
        batch = sample_arc_target(ctx.recipe.batch_size, data, device="cpu")
        batches.update(batch.numpy().tobytes())
        runner.step(batch.to(ctx.device))
        if step in checkpoints:
            scored, witness = runner.evaluate(lambda: arc.observe(trainer, generator=queries))
            frame = validate_observation(scored)
            frames.append({"step": step, **frame})
            curve.append({"step": step, **frame["metrics"]})
            witnesses.append({"step": step, "witness": witness})
            _event("observation", step=step, task=arc.TASK_ID, metrics=frame["metrics"], failed_bounds=frame["failed_bounds"])
    media = _save_observer_outputs(output, "scored-frames.pt", frames, kind="paired_arc_observations")
    evidence = {"scoring_weights": "live", "observations": curve, "live": curve[-1], "terminal_paths": list(witnesses),
                "controls": control_results, "host": host_receipt, "initial_parameters": initial,
                "batch_sequence_sha256": batches.hexdigest(), "scored_frames": media,
                "actual_training_gif": _render_training_gif(task, frames, output)}
    return runner.receipt(evidence, save_state=task["execution"]["produces_state"])


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def grade(task, evidence):
    steps = _checkpoints(task)
    curve, paths = evidence.get("observations"), evidence.get("terminal_paths")
    for records, expected in ((curve, steps), (paths, steps[-TERMINAL_CHECKS:])):
        if (not isinstance(records, list) or len(records) != len(expected) or any(
            not isinstance(row, dict) or row.get("step") != step for row, step in zip(records, expected)
        )):
            return "INCOMPLETE", "paired arc requires the full metric schedule and terminal path witnesses"
    if (evidence.get("live") != curve[-1] or evidence.get("executed_scoring_weights") != "live"
            or evidence.get("controls") != CONTROLS):
        return "INVALID", "paired arc terminal metrics, measured serving law or controls disagree"
    for field, count_key in (("actual_training_gif", "frames"), ("scored_frames", "observation_count")):
        artifact = evidence.get(field)
        if (not isinstance(artifact, dict) or not _digest(artifact.get("sha256"))
                or artifact.get(count_key) != len(steps)):
            return "INCOMPLETE", f"missing complete {field}"
    checkpoint, initial = evidence.get("provenance_checkpoint"), evidence.get("initial_parameters")
    if (not isinstance(checkpoint, dict) or checkpoint.get("completed_steps") != steps[-1]
            or not all(_digest(checkpoint.get(k)) for k in ("sha256", "state_sha256"))
            or not _digest(evidence.get("batch_sequence_sha256")) or not isinstance(initial, dict)
            or initial.keys() != {"generator", "discriminator", "prior"} or not all(map(_digest, initial.values()))):
        return "INCOMPLETE", "missing paired arc checkpoint, initial state or batch identity"
    for saved, point in zip(paths, curve[-TERMINAL_CHECKS:]):
        try:
            metrics = arc.regrade_witness(saved["witness"])
        except KeyError as error:
            return "INCOMPLETE", f"missing paired path measurement {error}"
        except (ValueError, TypeError, IndexError, RuntimeError) as error:
            return "INVALID", str(error)
        if any(point.get(name) != value for name, value in metrics.items()):
            return "INVALID", "reported paired arc metrics differ from the measured ordered paths"
    return None
