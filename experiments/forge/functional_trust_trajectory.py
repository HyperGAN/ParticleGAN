"""Observe a matched bank of finite perturbations of unmodified public trainers."""
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.func import functional_call, jvp

from benchmarks.toy_audit import api_aligned_laws_45 as host
from benchmarks.toy_audit import functional_trust_trajectory as probe

from .adapters import _event, _finite_tree, _host_receipt
from .artifacts import save_provenance_checkpoint
from .capability_probe_adapter import _render_training_gif
from .contracts import file_hash, stable_hash
from .functional_trust_contract import HOST, context_for
from .operator_parity import _arm_guards, _audit_step
from .priors import prior_policy_receipt
from .sampling import FIXED_FEATURE_PANELS, executed_receipt
from .state import state_digest


def build(request, task, width):
    ctx = context_for(request, task, "cpu")
    generator = ctx.construct(lambda: host.SaturatingTanhGenerator(z_dim=4, hidden=64, layers=3, out_dim=2, out_bound=3.),
                              component="generator")
    critic = ctx.construct(lambda: host.SimpleMLPDiscriminator(in_dim=2, hidden_dim=width, n_hidden=3, fourier=2),
                           component="discriminator")
    trainer = ctx.build_trainer(generator, critic, max_steps=HOST["trainer_schedule"])
    return ctx, trainer


def panels(ctx, trainer):
    def stream(name):
        return ctx.streams.generator("eval", component="trust", purpose=name)
    with torch.no_grad():
        z, _ = trainer.prior.sample(probe.QUERIES, generator=stream("prior_indices"), noise_generator=stream("prior_noise"))
    centers = torch.tensor(host._RARE_RAIL_CENTERS)
    common = centers[:4].repeat(8, 1) + host._RARE_RAIL_SIGMA * torch.randn((32, 2), generator=stream("common"))
    rare = centers[4] + host._RARE_RAIL_SIGMA * torch.randn((32, 2), generator=stream("rare"))
    return z.detach(), torch.cat([common, rare])


def _pack(g, d):
    return torch.cat([g.reshape(32, 2), d.reshape(2, 32).T], dim=1).double().detach().numpy()


def inject(trainer, arm):
    if arm != "baseline":
        module = trainer.D if arm[0] == "d" else trainer.G
        layer = [m for m in module.modules() if isinstance(m, torch.nn.Linear)][-1]
        with torch.no_grad():
            layer.bias[int(arm.startswith("gy"))] += probe.EPSILON * (-1 if arm[-1] == "-" else 1)


def train_step(trainer, ctx):
    data = ctx.streams.generator("data", component="target", purpose="training")
    trainer.step(host.sample_rare_rail_target(trainer.recipe.batch_size, data))


def _rng_position(ctx):
    positions = ctx.streams.audit()
    return state_digest({key: value for key, value in positions.items()
                         if ctx.streams.manifest()["bindings"][key]["family"] in {"noise", "prior", "data"}})


def trajectory(ctx, trainer, queries, arm, directory, audit, batches):
    inject(trainer, arm)
    values, tangents, positions, snapshots = [], [], [], []
    modules = (trainer.G, trainer.D)
    for horizon in range(probe.HORIZON + 1):
        positions.append(_rng_position(ctx))
        snapshots.append([{k: v.detach().clone() for k, v in net.state_dict().items()} for net in modules])
        before_rng = (ctx.streams.audit(), torch.get_rng_state())
        with torch.no_grad():
            values.append(_pack(*(net(q) for net, q in zip(modules, queries))))
        if before_rng[0] != ctx.streams.audit() or not torch.equal(before_rng[1], torch.get_rng_state()):
            raise ValueError("fixed functional queries consumed RNG")
        if horizon == probe.HORIZON:
            break
        if arm == "baseline":
            old = [{k: v.detach().clone() for k, v in net.named_parameters()} for net in modules]
        train_step(trainer, ctx)
        if arm == "baseline":
            directions = []
            for net, q, old_params in zip(modules, queries, old):
                delta = {k: v.detach() - old_params[k] for k, v in net.named_parameters()}
                _, tangent = jvp(lambda params, model=net, query=q: functional_call(model, params, (query,)), (old_params,), (delta,))
                directions.append(tangent)
            tangents.append(_pack(*directions))
    guards = _arm_guards(trainer, audit)
    if not _finite_tree(ctx.state_dict()):
        raise ValueError("nonfinite trajectory state")
    state = {"context": ctx.state_dict(), "streams": ctx.streams.state_dict(), "queries": queries, "arm": arm,
             "snapshots": snapshots, "batches": batches, "rng_positions": positions}
    checkpoint = save_provenance_checkpoint(directory, state, completed_steps=trainer.completed_steps)
    return np.stack(values), np.asarray(tangents), {"checkpoint": checkpoint, "guards": guards, "batches": batches, "rng_positions": positions,
                   "recipe_sha256": stable_hash(trainer.recipe.to_dict()), "queries_sha256": state_digest(queries)}


def run(request, task, output, device):
    if str(device) != "cpu" or torch.get_num_threads() != 1 or not torch.are_deterministic_algorithms_enabled():
        raise ValueError("functional trust requires a deterministic single-thread CPU worker")
    started = monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    context_for(request, task, device, root=Path(__file__).resolve().parents[2])
    raw, tangent, cohorts = [], [], {}
    for width in probe.WIDTHS:
        work = output / str(width)
        ctx, trainer = build(request, task, width)
        queries = panels(ctx, trainer)
        host_receipt = _host_receipt(HOST, None, trainer.G, trainer.D)
        initial = {name: state_digest(getattr(trainer, name).state_dict()) for name in ("G", "D", "prior")}
        warm_batches = []
        warm_audit = _audit_step(trainer, warm_batches)
        for _ in range(probe.WARMUP):
            train_step(trainer, ctx)
        warm = save_provenance_checkpoint(work / "warm", {"context": ctx.state_dict(), "streams": ctx.streams.state_dict(), "queries": queries},
                                          completed_steps=probe.WARMUP)
        arms, values = {}, []
        for arm in probe.IMPULSES:
            if arm == "baseline":
                audit, batches = warm_audit, warm_batches
            else:
                ctx, trainer = build(request, task, width)
                saved = torch.load(Path(warm["artifact_root"]) / warm["path"], weights_only=False)
                ctx.load_state_dict(saved["context"])
                queries = saved["queries"]
                batches = warm_batches[:probe.WARMUP]
                audit = _audit_step(trainer, batches)
            observed, jvps, arms[arm] = trajectory(ctx, trainer, queries, arm, work / arm, audit, batches)
            if arm == "baseline":
                tangent.append(jvps)
            values.append(observed)
            _event("trust_trajectory", width=width, arm=arm, horizons=probe.HORIZON)
        raw.append(np.stack(values))
        cohorts[str(width)] = {"initial": initial, "warm": warm, "arms": arms}
    raw, tangent = np.stack(raw), np.stack(tangent)
    observations, gain, _, _ = probe.score(raw, tangent)
    controls = probe.controls()
    if controls != probe.EXPECTED_CONTROLS:
        raise ValueError("functional trust semantic controls disagree with their declared outcomes")
    frames = []
    for i, row in enumerate(observations):
        failed = probe.failures(row)
        frames.append({"step": row["step"], "metrics": row, "failed_bounds": failed, "passed": not failed,
                       "views": [{"kind": "bar", "title": "Largest measured impulse gain at this horizon",
                                  "labels": ["64 common", "64 rare", "256 common", "256 rare"],
                                  "target": [2.] * 4, "samples": gain[:, :, i + 1].max(axis=1).ravel().tolist(),
                                  "caption": "Common and rare fixed queries in each critic width."}]})
        _event("observation", task=probe.ID, step=row["step"], metrics=row, failed_bounds=failed)
    witness = output / "functional-responses.npz"
    np.savez_compressed(witness, outputs=raw, jvp=tangent)
    primary = cohorts["256"]["arms"]["baseline"]
    evidence = {"cohorts": cohorts, "witness": {"name": witness.name, "sha256": file_hash(witness)},
                "artifact_root": str(output.resolve()), "controls": controls, "observations": observations,
                "live": observations[-1], "scoring_weights": "live", "executed_scoring_weights": "live",
                "actual_training_gif": _render_training_gif(task, frames, output),
                "host": host_receipt,
                "guards": {**primary["guards"], "all_finite": True, "unintended_rng_deviations": 0},
                "prior_policy": prior_policy_receipt(ctx.recipe, trainer.prior),
                **executed_receipt(FIXED_FEATURE_PANELS, eval_output_noise="clean")}
    return {**ctx.receipt(), "candidate_card": request["candidate"], "evidence": evidence,
            "cost": {"completed_steps": 10, "total_public_updates": 116, "adapter_loop_seconds": monotonic() - started}}
