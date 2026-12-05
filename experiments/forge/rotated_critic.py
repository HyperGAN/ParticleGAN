"""Measure recovery of an initially attenuated subspace in a matched pair of live critics."""
from collections import deque
import hashlib
from pathlib import Path
from time import monotonic

import torch

from .adapters import _checkpoints, _event, _finite_tree, _save_observer_outputs
from .api import CapabilityError, task_formulation_context
from .artifacts import save_provenance_checkpoint
from .capability_probe_adapter import _audit_rng_boundary, _render_training_gif
from .contracts import atomic_json, file_hash, stable_hash
from .matched_codebook import GUARDS, _arm_guards, _sha, _train_rng
from .mechanisms import MechanismAudit
from .priors import prior_noise_sigma, prior_policy_receipt
from .sampling import PARAMETER_MEASUREMENT, executed_receipt
from .state import state_digest


KIND = "rotated_critic_mode_recovery"
LAYER = "net.14.weight"
ARMS = ("weak", "healthy")
SOURCES = ("benchmarks/toy_audit/api_rotated_critic.py", "benchmarks/toy_audit/api_four_laws_4.py",
           "experiments/forge/rotated_critic.py", "experiments/forge/matched_codebook.py", "lib/toy_models.py")
EXPECTED_CONTROLS = {"restored": True, "unrecovered": False, "one_mode_only": False,
                     "reversed_orientation": False, "rotated_left_basis": False, "global_expansion": False,
                     "damaged_complement": False, "damaged_healthy_arm": False,
                     "complement_reflection": False, "off_axis_shear": False}


def validate_task(task, *, root=None):
    from benchmarks.toy_audit import api_rotated_critic as provider

    spec = provider.SPEC
    execution, evaluation = task["execution"], task["evaluation"]
    expected = {**executed_receipt(PARAMETER_MEASUREMENT, eval_output_noise="not_applied_to_measurement"),
                **{k: spec[k] for k in ("eval_samples", "observations", "minimum_stable_checks")},
                "kind": KIND, "scoring_weights": "live", "guards": GUARDS, "thresholds": provider.THRESHOLDS}
    if (task["id"] != KIND or task["adapter"] != "rotated_critic" or execution["host"] != KIND
            or execution["host_definition"] != spec or execution["steps"] != spec["steps"]
            or execution["resources"] != spec["resources"] or execution["prior"] != spec["prior"]
            or execution["execution_path"] != "public_trainer" or execution["prior_contract"] != "recipe_owned_v1"
            or execution["initializer"] != "deterministic_orthogonal" or any(evaluation.get(k) != v for k, v in expected.items())):
        raise ValueError("rotated-critic training, initialization or spectral measurement contract differs")
    if root is not None and evaluation.get("sources") != {f: file_hash(Path(root) / f) for f in SOURCES}:
        raise ValueError("rotated-critic source binding differs")


def context_for(request, task, device, *, root=None):
    validate_task(task, root=root)
    if request["protocol"].get("seed") != 0:
        raise CapabilityError(["rotated critic requires protocol seed 0"])
    ctx = task_formulation_context(request["candidate"], task, request["protocol"], device=device, root=root)
    prior = task["execution"]["prior"]
    if (ctx.recipe.prior_code_law != "table" or ctx.prior_config["kind"] != prior["kind"]
            or prior_noise_sigma(ctx.prior_config) != prior["sigma"]
            or ctx.prior_config["standardize"] != prior["standardize"] or ctx.recipe.serve_average):
        raise CapabilityError(["rotated critic requires the declared MoG table and live weights"])
    return ctx


def _controls():
    from benchmarks.toy_audit.api_rotated_critic import controls

    observed = controls()
    if set(observed) != set(EXPECTED_CONTROLS) or any(
        observed[name]["passed"] is not expected or observed[name]["expected_pass"] is not expected
        for name, expected in EXPECTED_CONTROLS.items()
    ):
        raise ValueError("rotated-critic control outcomes disagree with the declared scorer contract")
    return {name: row["passed"] for name, row in observed.items()}


def preflight(task, candidate, *, root=None):
    try:
        context_for({"candidate": candidate, "protocol": {"seed": 0}}, task, "cpu", root=root)
        _controls()
    except CapabilityError as error:
        return error.blockers
    except (KeyError, TypeError, ValueError, OSError) as error:
        return [str(error)]
    return []


def _record_batches_and_updates(trainer, batches, samples):
    audit = MechanismAudit(trainer.recipe, trainer.opt_d, [trainer.opt_g])
    original_step, original_sample = trainer.step, trainer.sample

    def counted(real, *, generator_real=None, **kwargs):
        for key, batch in (("discriminator", real), ("generator", real if generator_real is None else generator_real)):
            h = hashlib.sha256(bytes.fromhex(batches[key]))
            h.update(batch.detach().cpu().contiguous().numpy().tobytes())
            batches[key] = h.hexdigest()
        kwargs["collect_stats"] = True
        update = original_step(real, generator_real=generator_real, **kwargs)
        audit.observe_penalty(update.get("penalty_stats", {}))
        if not _finite_tree(update):
            raise FloatingPointError("nonfinite paired critic update")
        return update

    def count_samples(*args, **kwargs):
        samples.append(1)
        return original_sample(*args, **kwargs)

    trainer.step, trainer.sample = counted, count_samples
    return audit


def _verify_live_matrices(trainers, witness):
    for arm, trainer in trainers.items():
        if trainer.policy._fast is not None:
            raise ValueError("rotated critic requires the current training iterate")
        layer = trainer.D.get_parameter(LAYER).detach().cpu()
        if not torch.equal(torch.as_tensor(witness[f"{arm}_matrix"], dtype=layer.dtype), layer):
            raise ValueError(f"{arm} witness differs from the live measured layer")


def run(request, task, output_dir, device):
    from benchmarks.toy_audit import api_rotated_critic as provider
    from benchmarks.toy_audit.api_contract import validate_observation

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    ctx = context_for(request, task, device, root=Path(__file__).resolve().parents[2])
    controls = _controls()
    steps = task["execution"]["steps"]
    fixture = provider.build_case(KIND, components=ctx, max_steps=steps, device=device, seed=0)
    trainers = {"weak": fixture.trainer, "healthy": fixture.aux_trainers["healthy"]}
    initial = fixture.initialization_evidence
    _verify_live_matrices(trainers, initial)
    for arm, trainer in trainers.items():
        disc = trainer.D.state_dict()
        hashes = {"G": state_digest(trainer.G.state_dict()), "D": state_digest(disc),
                  "D_except_layer": state_digest({k: v for k, v in disc.items() if k != LAYER}),
                  "prior": state_digest(trainer.prior.state_dict())}
        if initial["arm_hashes"][arm] != hashes:
            raise ValueError("rotated-critic initialization evidence differs from constructed trainers")
    if any(trainer.recipe != ctx.recipe for trainer in trainers.values()):
        raise ValueError("paired critics require the same resolved recipe")
    batches = {arm: dict.fromkeys(("discriminator", "generator"), hashlib.sha256(b"").hexdigest()) for arm in ARMS}
    sample_calls = {arm: [] for arm in ARMS}
    audits = {arm: _record_batches_and_updates(trainer, batches[arm], sample_calls[arm])
              for arm, trainer in trainers.items()}
    curve, frames, rng_audits = [], [], []
    tail = deque(maxlen=task["evaluation"]["minimum_stable_checks"])
    checkpoints = set(_checkpoints(task))
    for step in range(1, steps + 1):
        fixture.step()
        if step not in checkpoints:
            continue
        rng = {arm: _train_rng(trainer) for arm, trainer in trainers.items()}
        if rng["weak"] != rng["healthy"] or any(
            digest != fixture.batch_sequence_sha256 for seen in batches.values() for digest in seen.values()
        ):
            raise ValueError("paired training streams or observed target batches diverged")
        contexts = fixture.contexts
        before = {arm: c.streams.audit() for arm, c in contexts.items()}
        cpu = torch.get_rng_state()
        cuda = torch.cuda.get_rng_state(ctx.device) if ctx.device.type == "cuda" else None
        for calls in sample_calls.values():
            calls.clear()
        scored, witness = fixture.observe()
        frame = validate_observation(scored)
        _verify_live_matrices(trainers, witness)
        if any(sample_calls.values()):
            raise ValueError("a training-output sampler was called by the direct layer measurement")
        for arm, c in contexts.items():
            rng_audits.append(_audit_rng_boundary(c, before[arm], cpu, cuda))
        if any(_train_rng(t) != rng[arm] for arm, t in trainers.items()):
            raise ValueError("rotated-critic observation consumed training randomness")
        frames.append({"step": step, **frame})
        curve.append({"step": step, **frame["metrics"]})
        tail.append({"step": step, "witness": witness})
        _event("observation", step=step, task=KIND, metrics=frame["metrics"], failed_bounds=frame["failed_bounds"])
    guards = {arm: _arm_guards(t, audits[arm]) for arm, t in trainers.items()}
    state = {"fixture": fixture.state_dict(), "streams": ctx.streams.state_dict()}
    checkpoint = save_provenance_checkpoint(output, state, completed_steps=fixture.completed_steps)
    if task["execution"]["produces_state"]:
        torch.save(state, output / "state.pt")
    media = _save_observer_outputs(output, "scored-frames.pt", frames, kind="rotated_critic_observations")
    policies = {arm: prior_policy_receipt(ctx.recipe, t.prior) for arm, t in trainers.items()}
    evidence = {"observations": curve, "live": curve[-1], "terminal_layers": list(tail),
                "initialization": initial, "scoring_weights": "live", "executed_scoring_weights": "live",
                "measured_layer": LAYER, "sampler_calls": {arm: len(samples) for arm, samples in sample_calls.items()},
                "prior_policy": policies["weak"], "healthy_prior_policy": policies["healthy"], "controls": controls,
                "batch_sequence_sha256": fixture.batch_sequence_sha256,
                "observed_batch_hashes": batches,
                "final_training_rng": {arm: _train_rng(t) for arm, t in trainers.items()},
                "guards": {**guards["weak"], "aux_trainers": {"healthy": guards["healthy"]},
                           "all_finite": _finite_tree(state),
                           "unintended_rng_deviations": sum(a["unintended_rng_deviations"] for a in rng_audits)},
                **executed_receipt(PARAMETER_MEASUREMENT, eval_output_noise="not_applied_to_measurement"),
                "actual_training_gif": _render_training_gif(task, frames, output), "scored_frames": media,
                "provenance_checkpoint": checkpoint}
    receipt = {**ctx.receipt(), "evidence": evidence,
               "cost": {"completed_steps": fixture.completed_steps, "adapter_loop_seconds": monotonic() - started,
                        "optimizer_updates": guards["weak"]["optimizer_updates"],
                        "arm_optimizer_updates": {arm: g["optimizer_updates"] for arm, g in guards.items()}}}
    atomic_json(output / "adapter-receipt.json", receipt)
    return receipt


def grade(task, evidence):
    from benchmarks.toy_audit.api_rotated_critic import regrade_witness

    steps = _checkpoints(task)
    curve, tail = evidence.get("observations"), evidence.get("terminal_layers")
    for rows, expected in ((curve, steps), (tail, steps[-task["evaluation"]["minimum_stable_checks"]:])):
        if (not isinstance(rows, list) or len(rows) != len(expected) or any(
            not isinstance(row, dict) or row.get("step") != step for row, step in zip(rows, expected)
        )):
            return "INCOMPLETE", "missing rotated-critic curve or terminal layer witnesses"
    if (evidence.get("live") != curve[-1] or evidence.get("controls") != EXPECTED_CONTROLS
            or evidence.get("measured_layer") != LAYER or evidence.get("sampler_calls") != dict.fromkeys(ARMS, 0)
            or evidence.get("executed_scoring_weights") != "live"
            or evidence.get("healthy_prior_policy") != evidence.get("prior_policy")):
        return "INVALID", "rotated-critic control, measurement or prior policies differ"
    if set(evidence.get("guards", {}).get("aux_trainers", {})) != {"healthy"}:
        return "INCOMPLETE", "healthy reference trainer guards are required"
    rng, batch = evidence.get("final_training_rng"), evidence.get("batch_sequence_sha256")
    if not _sha(batch) or not isinstance(rng, dict) or rng.keys() != set(ARMS) or not all(map(_sha, rng.values())):
        return "INCOMPLETE", "missing paired RNG or batch identity"
    expected_batches = {arm: {"generator": batch, "discriminator": batch} for arm in ARMS}
    if rng["weak"] != rng["healthy"] or evidence.get("observed_batch_hashes") != expected_batches:
        return "INVALID", "paired training RNGs or observed batch digests diverge"
    for key, count in (("actual_training_gif", "frames"), ("scored_frames", "observation_count")):
        media = evidence.get(key)
        if not isinstance(media, dict) or not _sha(media.get("sha256")) or media.get(count) != len(steps):
            return "INCOMPLETE", f"missing complete {key}"
    ckpt = evidence.get("provenance_checkpoint")
    if (not isinstance(ckpt, dict) or ckpt.get("completed_steps") != steps[-1]
            or not _sha(ckpt.get("state_sha256")) or not _sha(ckpt.get("sha256"))):
        return "INCOMPLETE", "rotated-critic checkpoint or batch identity is missing"
    manifest = ckpt.get("artifact_manifest", {})
    if (ckpt.get("path") != "provenance-state.pt" or type(ckpt.get("bytes")) is not int or ckpt["bytes"] <= 0
            or manifest.get("files") != {ckpt["path"]: {"sha256": ckpt["sha256"], "size": ckpt["bytes"]}}
            or manifest.get("sha256") != stable_hash(manifest["files"])):
        return "INVALID", "rotated-critic checkpoint and manifest disagree"
    try:
        initial = evidence["initialization"]
        for saved, point in zip(tail, curve[-len(tail):]):
            metrics = regrade_witness(initial, saved["witness"])
            if any(point.get(k) != v for k, v in metrics.items()):
                return "INVALID", "reported spectral metrics differ from observed live layers"
    except KeyError as error:
        return "INCOMPLETE", f"missing rotated-critic witness {error}"
    except (ValueError, TypeError, AttributeError, IndexError, RuntimeError) as error:
        return "INVALID", str(error)
    return None
