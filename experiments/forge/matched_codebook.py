"""Run and verify the paired zero/jitter codebook diagnostic on the public trainers."""
import re
from functools import wraps
from pathlib import Path
from time import monotonic

import torch

from .adapters import (
    _checkpoints,
    _event,
    _finite_tree,
    _host_receipt,
    _save_observer_outputs,
)
from .api import CapabilityError, task_formulation_context
from .artifacts import save_provenance_checkpoint
from .capability_probe_adapter import (
    _audit_rng_boundary,
    _count_updates,
    _render_training_gif,
)
from .contracts import atomic_json, file_hash, stable_hash
from .mechanisms import MechanismAudit, mechanism_blockers
from .priors import prior_noise_sigma, prior_policy_receipt
from .sampling import PUBLIC_PRIOR_CLEAN, executed_receipt
from .state import state_digest

KIND = "matched_hex_codebook_noise"
GUARDS = {"finite_state": True, "optimizer_roles": ["generator", "discriminator", "prior"],
          "exact_optimizer_updates": True, "mechanism_exercised": True, "rng_isolation": True}


def validate_task(task, *, root=None):
    from benchmarks.toy_audit.api_matched_codebook import SPECS, THRESHOLDS

    spec = SPECS[KIND]
    execution, evaluation = task["execution"], task["evaluation"]
    if (task["id"] != KIND or task["adapter"] != "matched_codebook" or execution["host"] != KIND
            or evaluation["kind"] != KIND or execution["host_definition"] != spec
            or execution["resources"] != spec["resources"] or execution["prior"] != spec["prior"]
            or execution["steps"] != spec["steps"] or execution["initializer"] != "deterministic_orthogonal"
            or execution["prior_contract"] != "recipe_owned_v1" or execution["execution_path"] != "public_trainer"):
        raise ValueError("matched codebook host, resource, prior or update contract differs")
    expected = {**executed_receipt(PUBLIC_PRIOR_CLEAN, eval_output_noise="clean"),
                **{key: spec[key] for key in ("eval_samples", "observations", "minimum_stable_checks")},
                "scoring_weights": "live", "thresholds": THRESHOLDS[KIND], "guards": GUARDS}
    if any(evaluation.get(key) != value for key, value in expected.items()):
        raise ValueError("matched codebook scorer or sampling contract differs")
    if root is not None:
        sources = evaluation.get("sources", {})
        required = ("benchmarks/toy_audit/api_matched_codebook.py", "experiments/forge/matched_codebook.py",
                    "benchmarks/toy_audit/api_four_laws_123.py", "experiments/forge/matched_codebook_evidence.py")
        if any(sources.get(path) != file_hash(Path(root) / path) for path in required):
            raise ValueError("matched codebook source binding differs")


def context_for(request, task, device, *, root=None):
    validate_task(task, root=root)
    if request.get("protocol", {}).get("seed") != 0:
        raise CapabilityError(["matched codebook requires protocol seed 0"])
    context = task_formulation_context(request["candidate"], task, request["protocol"], device=device, root=root)
    prior = task["execution"]["prior"]
    if (context.recipe.prior_code_law != "table" or context.prior_config["kind"] != prior["kind"]
            or prior_noise_sigma(context.prior_config) != prior["sigma"]
            or context.prior_config["standardize"] != prior["standardize"] or context.recipe.serve_average):
        raise CapabilityError(["matched codebook requires the declared table MoG and live serving"])
    return context


def preflight(task, candidate, *, root=None):
    try:
        context_for({"candidate": candidate, "protocol": {"seed": 0}}, task, "cpu", root=root)
    except CapabilityError as error:
        return error.blockers
    except (ValueError, TypeError, KeyError, OSError) as error:
        return [str(error)]
    return []


def _train_rng(trainer):
    return state_digest({name: getattr(trainer, name).get_state()
                         for name in trainer._STREAMS if name != "eval_generator"})


def _audit_trainer(trainer, samples):
    """Observe actual update statistics and sampler inputs on each arm."""
    audit = MechanismAudit(trainer.recipe, trainer.opt_d, [trainer.opt_g])
    step, sample = trainer.step, trainer.sample

    @wraps(step)
    def recorded_step(*args, **kwargs):
        kwargs["collect_stats"] = True
        update = step(*args, **kwargs)
        audit.observe_penalty(update.get("penalty_stats", {}))
        if not _finite_tree(update):
            raise FloatingPointError("nonfinite matched codebook update")
        return update

    @wraps(sample)
    def recorded_sample(n, **kwargs):
        weights = "ema" if kwargs.get("ema", False) else "live"
        if (kwargs.get("output_noise", False) or weights != "live" or kwargs.get("fixed_first_n", False)
                or kwargs.get("offset", 0) != 0 or trainer.policy._fast is not None):
            raise ValueError("matched codebook requires sampled clean live public prior")
        rng = kwargs.get("generator", trainer.eval_generator)
        samples.append((n, state_digest(rng.get_state()), weights))
        return sample(n, **kwargs)

    trainer.step, trainer.sample = recorded_step, recorded_sample
    return audit


def _arm_guards(trainer, audit):
    mechanisms = audit.receipt()
    return {"completed_steps": trainer.completed_steps,
            "optimizer_updates": {"generator": _count_updates(trainer.opt_g, trainer.G.parameters()),
                                  "discriminator": _count_updates(trainer.opt_d, trainer.D.parameters()),
                                  "prior": _count_updates(trainer.opt_g, trainer.prior.parameters())},
            "mechanism_audit": mechanisms,
            "hooks_exercised": (trainer.opt_d.record.observed_steps == trainer.completed_steps
                                and not mechanism_blockers(mechanisms))}


def run(request, task, output_dir, device):
    from benchmarks.toy_audit import api_matched_codebook as provider
    from benchmarks.toy_audit.api_contract import validate_observation

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    context = context_for(request, task, device, root=Path(__file__).resolve().parents[2])
    controls = provider.oracle_controls()
    if not controls or any(row["passed"] is not row["expected_pass"] for row in controls.values()):
        raise ValueError("matched codebook scorer control failed")
    spec = task["execution"]["host_definition"]
    fixture = provider.build_case(KIND, components=context, device=device, seed=0, max_steps=spec["steps"])
    trainers = {"zero": fixture.trainer, "jitter": fixture.aux_trainers["jitter"]}
    initial = {arm: {name: state_digest(model.state_dict()) for name, model in
                     (("generator", trainer.G), ("discriminator", trainer.D), ("prior", trainer.prior))}
               for arm, trainer in trainers.items()}
    if initial["zero"] != initial["jitter"] or any(t.recipe != context.recipe for t in trainers.values()):
        raise ValueError("matched codebook initialization or resolved recipe differs between endpoints")
    host = _host_receipt(spec, None, fixture.trainer.G, fixture.trainer.D)
    samples = {arm: [] for arm in trainers}
    audits = {arm: _audit_trainer(trainer, samples[arm]) for arm, trainer in trainers.items()}
    frames, observations, rng_audits, matched = [], [], [], []
    checkpoints = set(_checkpoints(task))
    for step in range(1, spec["steps"] + 1):
        fixture.step()
        if step not in checkpoints:
            continue
        rng = {arm: _train_rng(trainer) for arm, trainer in trainers.items()}
        if rng["zero"] != rng["jitter"]:
            raise ValueError(f"training RNG streams differ between endpoints at update {step}")
        for draws in samples.values():
            draws.clear()
        before = context.streams.audit()
        cpu = torch.get_rng_state()
        cuda = torch.cuda.get_rng_state(context.device) if context.device.type == "cuda" else None
        frame = validate_observation(fixture.observe(n=spec["eval_samples"], seed=10000))
        rng_audits.append(_audit_rng_boundary(context, before, cpu, cuda))
        if any(_train_rng(t) != rng[arm] for arm, t in trainers.items()):
            raise ValueError("codebook evaluation consumed a training stream")
        if (samples["zero"] != samples["jitter"] or len(samples["zero"]) != 1
                or samples["zero"][0][0] != spec["eval_samples"]):
            raise ValueError("codebook evaluation requires equal actual sample streams on both arms")
        matched.append({"step": step, "training_rng_sha256": rng,
                        "evaluation_rng_sha256": {arm: draws[0][1] for arm, draws in samples.items()}})
        frames.append({**frame, "step": step, "elapsed_seconds": monotonic() - started})
        observations.append({"step": step, **frame["metrics"]})
        _event("observation", task=KIND, step=step, metric_passed=frame["passed"], metrics=frame["metrics"])
    state = {"fixture": fixture.state_dict(), "streams": context.streams.state_dict()}
    guards = {arm: _arm_guards(t, audits[arm]) for arm, t in trainers.items()}
    media = _save_observer_outputs(output, "scored-frames.pt", frames, kind="matched_codebook_observations")
    evidence = {"observations": observations, "live": observations[-1], "host": host, "scored_frames": media,
                "initial_parameters": initial["zero"], "aux_initial_parameters": {"jitter": initial["jitter"]},
                "batch_sequence_sha256": fixture.batch_sequence_sha256, "matched_streams": matched,
                "endpoints": fixture.endpoint_receipt(), "scoring_weights": "live",
                "executed_scoring_weights": samples["zero"][0][2],
                "guards": {**guards["zero"], "aux_trainers": {"jitter": guards["jitter"]},
                           "all_finite": _finite_tree(state),
                           "unintended_rng_deviations": sum(r["unintended_rng_deviations"] for r in rng_audits)},
                "prior_policy": prior_policy_receipt(context.recipe, fixture.trainer.prior),
                "rng_audits": rng_audits, "actual_training_gif": _render_training_gif(task, frames, output),
                **executed_receipt(PUBLIC_PRIOR_CLEAN, eval_output_noise="clean")}
    evidence["provenance_checkpoint"] = save_provenance_checkpoint(output, state, completed_steps=fixture.completed_steps)
    if task["execution"]["produces_state"]:
        torch.save(state, output / "state.pt")
    receipt = {**context.receipt(), "api_components": list(fixture.api_components), "evidence": evidence,
               "cost": {"completed_steps": fixture.completed_steps, "optimizer_updates": guards["zero"]["optimizer_updates"],
                        "arm_updates": {arm: g["optimizer_updates"] for arm, g in guards.items()},
                        "adapter_loop_seconds": monotonic() - started}}
    atomic_json(output / "adapter-receipt.json", receipt)
    return receipt


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def grade(task, evidence):
    from .matched_codebook_evidence import check_endpoints

    steps = _checkpoints(task)
    for name in ("observations", "matched_streams"):
        rows = evidence.get(name)
        if not isinstance(rows, list) or len(rows) != len(steps) or any(
            not isinstance(row, dict) or row.get("step") != step for row, step in zip(rows, steps)
        ):
            return "INCOMPLETE", f"missing complete matched codebook {name}"
    if evidence.get("live") != evidence["observations"][-1]:
        return "INVALID", "final live metrics disagree with the last observation"
    for row in evidence["matched_streams"]:
        for key in ("training_rng_sha256", "evaluation_rng_sha256"):
            pair = row.get(key)
            if not isinstance(pair, dict) or set(pair) != {"zero", "jitter"} or not all(map(_sha, pair.values())):
                return "INCOMPLETE", f"missing endpoint {key} at step {row['step']}"
            if pair["zero"] != pair["jitter"]:
                return "INVALID", f"endpoint {key} differs at step {row['step']}"
    guards = evidence.get("guards")
    if not isinstance(guards, dict) or set(guards.get("aux_trainers") or {}) != {"jitter"}:
        return "INCOMPLETE", "missing paired trainer guards"
    initial = evidence.get("initial_parameters")
    if not isinstance(initial, dict) or set(initial) != {"generator", "discriminator", "prior"} or not all(
        map(_sha, initial.values())
    ):
        return "INCOMPLETE", "missing initial model or prior hash"
    aux_initial = evidence.get("aux_initial_parameters")
    if not isinstance(aux_initial, dict) or initial != aux_initial.get("jitter"):
        return "INVALID", "paired initial model or prior hashes differ"
    for key, count_key in (("actual_training_gif", "frames"), ("scored_frames", "observation_count")):
        media = evidence.get(key)
        if not isinstance(media, dict) or not _sha(media.get("sha256")) or media.get(count_key) != len(steps):
            return "INCOMPLETE", f"missing complete {key}"
    ckpt = evidence.get("provenance_checkpoint")
    if (not isinstance(ckpt, dict) or not _sha(ckpt.get("sha256")) or not _sha(ckpt.get("state_sha256"))
            or ckpt.get("completed_steps") != steps[-1]):
        return "INCOMPLETE", "missing complete paired checkpoint"
    manifest = ckpt.get("artifact_manifest")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        return "INCOMPLETE", "missing paired checkpoint manifest"
    files = manifest["files"]
    if (ckpt.get("path") != "provenance-state.pt" or type(ckpt.get("bytes")) is not int or ckpt["bytes"] <= 0
            or files != {ckpt["path"]: {"size": ckpt["bytes"], "sha256": ckpt["sha256"]}}
            or stable_hash(files) != manifest.get("sha256")):
        return "INVALID", "paired checkpoint and manifest disagree"
    return check_endpoints(task, evidence)
