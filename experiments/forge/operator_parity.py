"""Forge execution of the fixed-query residual Linear/Conv2d update-parity diagnostic."""
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from time import monotonic

import torch

from benchmarks.toy_audit import api_aligned_laws_45 as host
from benchmarks.toy_audit.operator_parity import observe, semantic_controls, step_error

from .adapters import _event, _finite_tree, _host_receipt
from .aligned_laws_adapter import _audit_rng_boundary
from .artifacts import save_provenance_checkpoint
from .capability_probe_adapter import _count_updates, _render_training_gif
from .contracts import atomic_json, stable_hash
from .mechanisms import MechanismAudit, mechanism_blockers
from .operator_parity_contract import FIXTURE_ID, context_for
from .priors import prior_policy_receipt
from .sampling import FIXED_FEATURE_PANELS, executed_receipt
from .state import state_digest


def _audit_step(trainer, batch_hashes):
    """Read the tensors arriving at each public trainer before the update."""
    audit = MechanismAudit(trainer.recipe, trainer.opt_d, [trainer.opt_g])
    public_step = trainer.step

    @wraps(public_step)
    def recorded(real, **kwargs):
        batch_hashes.append(state_digest(real.detach().reshape(len(real), -1)))
        kwargs["collect_stats"] = True
        update = public_step(real, **kwargs)
        audit.observe_penalty(update.get("penalty_stats", {}))
        return update

    trainer.step = recorded
    return audit


def _arm_guards(trainer, audit):
    mechanisms = audit.receipt()
    a2 = trainer.prior_mechanisms["a2"]
    hooks = (trainer.opt_d.record.observed_steps == trainer.completed_steps and not mechanism_blockers(mechanisms)
             and (not a2["requested"] or (a2["enabled"] and trainer.latent_history is not None)))
    return {"completed_steps": trainer.completed_steps, "hooks_exercised": hooks, "mechanism_audit": mechanisms,
            "optimizer_updates": {"generator": _count_updates(trainer.opt_g, trainer.G.parameters()),
                                  "discriminator": _count_updates(trainer.opt_d, trainer.D.parameters()),
                                  "prior": _count_updates(trainer.opt_g, trainer.prior.parameters())}}


def _stream_digest(trainer):
    return state_digest({key: getattr(trainer, key).get_state() for key in trainer._STREAMS})


def _observe_inputs(fixture, queries, trainers):
    """Hash the actual tensors entering each live player during this observation."""
    captured = {arm: {} for arm in trainers}

    def capture(arm, role):
        def hook(_model, args):
            if role in captured[arm]:
                raise ValueError("unexpected repeated functional parity query")
            captured[arm][role] = args[0].detach().clone()
        return hook

    with ExitStack() as hooks:
        for arm, trainer in trainers.items():
            for role in queries:
                hooks.enter_context(getattr(trainer, role).register_forward_pre_hook(capture(arm, role)))
        panels = observe(fixture, queries)
    return panels, {arm: state_digest(actual) for arm, actual in captured.items()}


def _displacements(previous, current):
    rows = {}
    shuffled_max = 0.0
    for role, features in current["linear"].items():
        rows[role] = {}
        for name, after in features.items():
            before = previous["linear"][role][name]
            error, motion = step_error(before, after, previous["conv"][role][name], current["conv"][role][name])
            rows[role][name] = [motion, error * max(motion, 1e-6)]
            shuffled, _ = step_error(before, after, before.roll(1, 0), after.roll(1, 0))
            shuffled_max = max(shuffled_max, shuffled)
    return rows, shuffled_max


def run(request, task, output, device):
    if (torch.device(device).type != "cpu" or torch.get_num_threads() != 1
            or not torch.are_deterministic_algorithms_enabled() or torch.get_default_dtype() != torch.float32):
        raise ValueError("operator parity requires deterministic single-thread CPU float32")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    context = context_for(request, task, device, root=Path(__file__).resolve().parents[2])
    steps = task["execution"]["steps"]
    fixture = host.build_case(FIXTURE_ID, seed=context.streams.seed, device=context.device,
                              max_steps=steps, components=context)
    trainers = {"linear": fixture.trainer, "conv1x1": fixture.aux_trainers["conv1x1"]}
    for trainer in trainers.values():
        if any(p.dtype != torch.float32 for model in (trainer.G, trainer.D, trainer.prior) for p in model.parameters()):
            raise ValueError("operator parity requires FP32 model and prior parameters")
    initial = {arm: {"prior_sha256": state_digest(t.prior.state_dict()), "recipe_sha256": state_digest(t.recipe.to_dict()),
                     "rng_sha256": _stream_digest(t)} for arm, t in trainers.items()}
    spec = task["execution"]["host_definition"]
    host_receipt = _host_receipt(spec, None, fixture.trainer.G, fixture.trainer.D)
    threshold = {name: bound for name, _, bound in task["evaluation"]["thresholds"]}
    limit = threshold["max_relative_step_error"]
    synthetic_ok = semantic_controls(limit)
    count = task["evaluation"]["eval_samples"]
    # These are the three dedicated, fixed evaluation streams in the protocol.
    eval_generators = {k: torch.Generator(device=context.device if k != "target" else "cpu").manual_seed(seed)
                       for k, seed in spec["query_rng_seeds"].items()}
    with torch.no_grad():
        latents, _ = fixture.trainer.prior.sample(count, generator=eval_generators["prior_indices"],
                                                  noise_generator=eval_generators["prior_noise"])
    queries = {"G": latents, "D": host.sample_resbn32_target(count, eval_generators["target"]).to(context.device)}
    previous, input_digests = _observe_inputs(fixture, queries, trainers)
    initial_error = max((value - previous["conv"][role][name]).abs().max().item()
                        for role, layers in previous["linear"].items() for name, value in layers.items())
    batches = {arm: [] for arm in trainers}
    audits = {arm: _audit_step(t, batches[arm]) for arm, t in trainers.items()}
    displacements, frames, observations, rng_audits = [], [], [], []
    rng_positions, shuffled_errors = [], []
    peak = {"G": 0.0, "D": 0.0}
    worst, shuffled_max = 0.0, 0.0
    matched_rng = True
    finite = True

    def checkpoint(path, step):
        state = {"fixture": fixture.state_dict(), "streams": context.streams.state_dict(),
                 "query_panels": queries, "eval_rng": {k: rng.get_state() for k, rng in eval_generators.items()},
                 "previous_features": previous, "displacements": displacements, "observations": observations,
                 "batch_hashes": batches, "rng_positions": rng_positions, "shuffled_step_errors": shuffled_errors,
                 "shuffled_reference_max_step_error": shuffled_max}
        receipt = save_provenance_checkpoint(path, state, completed_steps=step)
        trained = state["fixture"]
        receipt["trainer_state_sha256_by_arm"] = {
            "linear": state_digest(trained["trainer"]), "conv1x1": state_digest(trained["aux_trainers"]["conv1x1"])}
        return receipt

    for step in range(1, steps + 1):
        update = fixture.step()
        finite &= _finite_tree(update)
        if batches["linear"] != batches["conv1x1"] or len(batches["linear"]) != step:
            raise ValueError("paired trainers received different batches")
        before = {arm: _stream_digest(t) for arm, t in trainers.items()}
        stream_positions, cpu = context.streams.audit(), torch.get_rng_state()
        cuda = torch.cuda.get_rng_state(context.device) if context.device.type == "cuda" else None
        current, observed_inputs = _observe_inputs(fixture, queries, trainers)
        if observed_inputs != input_digests:
            raise ValueError("functional parity query coordinates changed after initialization")
        rng = _audit_rng_boundary(context, stream_positions, cpu, cuda)
        for arm, t in trainers.items():
            if before[arm] != _stream_digest(t):
                rng["unintended_rng_deviations"] += 1
                rng["unintended_streams"].append(arm)
        rng_audits.append(rng)
        matched_rng &= before["linear"] == before["conv1x1"]
        rng_positions.append(before)
        rows, shuffled = _displacements(previous, current)
        displacements.append(rows)
        shuffled_errors.append(shuffled)
        shuffled_max = max(shuffled_max, shuffled)
        for role, layers in rows.items():
            for motion, difference in layers.values():
                peak[role] = max(peak[role], motion)
                worst = max(worst, difference / max(motion, 1e-6))
        metrics = {"max_relative_step_error": worst, "generator_peak_rms_step": peak["G"], "critic_peak_rms_step": peak["D"]}
        failed = [name for name, op, bound in task["evaluation"]["thresholds"]
                  if not (metrics[name] <= bound if op == "<=" else metrics[name] >= bound)]
        observations.append({"step": step, **metrics})
        changes = {arm: current[arm]["G"]["output"] - previous[arm]["G"]["output"] for arm in ("linear", "conv")}
        frames.append({"step": step, "passed": not failed, "failed_bounds": failed, "metrics": metrics,
                       "views": [{"kind": "scatter", "title": "Paired generator output change on fixed latent queries",
                                  "target": changes["linear"][:, :2].cpu(), "samples": changes["conv"][:, :2].cpu(),
                                  "caption": "Gray: Linear reference. Red: Conv2d twin. Gates include both players and every block."}]})
        previous = current
        _event("observation", task=task["id"], step=step, metrics=metrics, failed_bounds=failed)
        if step == steps // 2:
            midpoint = checkpoint(output / "midpoint", step)

    arm_guards = {arm: _arm_guards(t, audits[arm]) for arm, t in trainers.items()}
    final = checkpoint(output, steps)
    states = {arm: t.state_dict() for arm, t in trainers.items()}
    finite &= all(_finite_tree(state) for state in states.values())
    value = {"initial_by_arm": initial, "initial_max_abs_error": initial_error,
             "roles": ["G", "D"], "observed_layers": list(previous["linear"]["G"]),
             "layers_per_role": len(previous["linear"]["G"]), "displacements": displacements,
             "batches_sha256": state_digest(batches["linear"]), "batch_hashes_by_arm": batches,
             "query_panels_by_arm": input_digests, "rng_hashes_by_step": rng_positions,
             "shuffled_step_errors": shuffled_errors,
             "query_panels_sha256": state_digest(queries), "synthetic_controls_passed": synthetic_ok,
             "shuffled_reference_max_step_error": shuffled_max, "matched_training_rng": matched_rng,
             "final_state_by_arm": {arm: state_digest(state) for arm, state in states.items()}}
    evidence = {"operator_parity": value, "observations": observations, "live": observations[-1],
                "scoring_weights": "live", "executed_scoring_weights": "live", "host": host_receipt,
                "prior_policy": prior_policy_receipt(context.recipe, fixture.trainer.prior),
                "batch_sequence_sha256": fixture.batch_sequence_sha256, "rng_audits": rng_audits,
                "guards": {**arm_guards["linear"], "all_finite": finite,
                           "unintended_rng_deviations": sum(row["unintended_rng_deviations"] for row in rng_audits),
                           "aux_trainers": {"conv1x1": arm_guards["conv1x1"]}},
                "midpoint_checkpoint": midpoint, "provenance_checkpoint": final,
                "actual_training_gif": _render_training_gif(task, frames, output),
                **executed_receipt(FIXED_FEATURE_PANELS, eval_output_noise="clean")}
    receipt = {**context.receipt(), "candidate_card": request["candidate"],
               "candidate_card_sha256": stable_hash(request["candidate"]),
               "api_components": list(fixture.api_components), "evidence": evidence,
               "cost": {"completed_steps": fixture.completed_steps, "optimizer_updates": arm_guards["linear"]["optimizer_updates"],
                        "arm_updates": {arm: g["optimizer_updates"] for arm, g in arm_guards.items()},
                        "adapter_loop_seconds": monotonic() - started}}
    atomic_json(output / "adapter-receipt.json", receipt)
    return receipt
