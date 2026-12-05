"""Paired held-out margin decomposition on public hostile-ring training trajectories."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from time import monotonic

import torch

from benchmarks.toy_audit import api_imbalance_nash as nash
from benchmarks.toy_audit import two_player_balance as probe

from .adapters import _event, _finite_tree
from .api import CapabilityError, task_formulation_context
from .contracts import file_hash, stable_hash
from .four_laws import _count_updates
from .priors import prior_policy_receipt
from .sampling import FIXED_FEATURE_PANELS, executed_receipt
from .state import state_digest

TASK = "two_player_balance_windows"
ROOT = Path(__file__).resolve().parents[2]
SOURCES = (
    "benchmarks/toy_audit/two_player_balance.py",
    "benchmarks/toy_audit/api_imbalance_nash.py",
    "experiments/forge/two_player_balance.py",
    "experiments/forge/two_player_balance_grading.py",
)
RESOURCES = {"batch_size": 128, "num_particles": 256, "z_dim": 4}
BUDGET = {"gpus": 0, "gpu_memory_mb": 0, "allow_cpu": True, "cpu_threads": 1, "timeout_seconds": 300}
GUARDS = {
    "finite_state": True,
    "optimizer_roles": ["generator", "discriminator", "prior"],
    "exact_optimizer_updates": True,
    "rng_isolation": True,
}
EXPECTED_CONTROLS = {
    "balanced": True,
    "frozen_critic": False,
    "reversed_generator": False,
    "dominance": False,
    "oscillation": False,
    "both_frozen": False,
    "critic_independent": False,
    "gauge_shift": True,
}
PRIOR = {"kind": "mog", "sigma": 0.1, "standardize": False}
LAW = executed_receipt(FIXED_FEATURE_PANELS, eval_output_noise="clean")


def validate_task(task, root=None):
    ex, ev = task["execution"], task["evaluation"]
    host = {
        "hosts": list(probe.HOSTS),
        "source_definitions": {h: stable_hash(nash.HOST_DEFINITIONS[h]) for h in probe.HOSTS},
        "window": probe.WINDOW,
        "panel": probe.PANEL,
    }
    if (
        task["id"] != TASK
        or task["adapter"] != TASK
        or task["resources"] != BUDGET
        or ex["host"] != TASK
        or ex["host_definition"] != host
        or ex["steps"] != probe.STEPS
        or ex["resources"] != RESOURCES
        or ex["original_schedule_horizon"] != 1600
        or ex["initializer"] != "deterministic_orthogonal"
        or ex["execution_path"] != "public_trainer"
        or ex["prior"] != PRIOR
        or ex["prior_contract"] != "recipe_owned_v1"
        or ex["produces_state"] is not False
        or ev["thresholds"] != probe.THRESHOLDS
        or ev["kind"] != TASK
        or ev["observations"] != len(probe.SCHEDULE)
        or ev["minimum_stable_checks"] != len(probe.SCHEDULE)
        or ev["scoring_weights"] != "live"
        or ev["eval_samples"] != probe.PANEL
        or ev["guards"] != GUARDS
        or any(ev[k] != v for k, v in LAW.items())
        or set(ev["sources"]) != set(SOURCES)
    ):
        raise ValueError("two-player host, sampling, update or measurement contract differs")
    if root and ev["sources"] != {s: file_hash(Path(root) / s) for s in SOURCES}:
        raise ValueError("two-player evidence sources differ")


def context_for(request, task, device, *, root=None):
    validate_task(task, root)
    if request["protocol"]["seed"] != 0 or str(device) != "cpu":
        raise CapabilityError(["two-player diagnostic requires protocol seed zero and one CPU thread"])
    ctx = task_formulation_context(request["candidate"], task, request["protocol"], device=device, root=root)
    if (
        ctx.recipe.serve_average
        or ctx.recipe.prior_code_law != "table"
        or ctx.prior_config["kind"] != "mog"
        or ctx.recipe.total_steps not in (None, 1600)
    ):
        raise CapabilityError(
            ["two-player diagnostic needs a live MoG-table public trainer with its original horizon"]
        )
    return ctx


def preflight(task, candidate, *, root=None):
    try:
        context_for({"candidate": candidate, "protocol": {"seed": 0}}, task, "cpu", root=root)
        if probe.controls() != EXPECTED_CONTROLS:
            raise ValueError("two-player semantic controls failed")
    except (ValueError, KeyError, TypeError, OSError) as err:
        return [str(err)]
    return []


def setup(request, task, host):
    ctx = context_for(request, task, "cpu")
    spec = nash.HOST_DEFINITIONS[host]
    gen = ctx.construct(lambda: nash.build_models_for_spec(spec, z_dim=4)[0], component="generator")
    disc = ctx.construct(lambda: nash.build_models_for_spec(spec, z_dim=4)[1], component="discriminator")
    trainer = ctx.build_trainer(gen, disc, max_steps=1600)
    data = ctx.streams.generator("data", component="target", purpose="training")
    eval_rng = ctx.streams.generator("eval", component="diagnostic", purpose="panel")
    with torch.no_grad():
        latent, _ = trainer.prior.sample(probe.PANEL, generator=eval_rng)
        real = nash.sample_target_for_kind(host, probe.PANEL, eval_rng)
    return ctx, trainer, data, latent.detach(), real


@contextmanager
def observe(ctx):
    named = ctx.streams.audit()
    cpu = torch.get_rng_state()
    with torch.no_grad():
        yield
    if ctx.streams.audit() != named or not torch.equal(torch.get_rng_state(), cpu):
        raise ValueError("two-player panel read consumed an RNG stream")


@torch.no_grad()
def logits(trainer, real, fake):
    return torch.stack((trainer.D(real).flatten(), trainer.D(fake).flatten()))


def suppressed_step(trainer, batch):
    # Keep all forward values and their formulation-specific metadata intact.
    # Only the disposable restored trainer uses this backward observation.
    calls = []

    def intercept(module, inputs, result):
        if not module.training and inputs[0].requires_grad and result.requires_grad:

            def remove(grad):
                calls.append(1)
                return torch.zeros_like(grad)

            result.register_hook(remove)

    with trainer.D.register_forward_hook(intercept):
        trainer.step(batch)
    if not calls:
        raise ValueError("generator-phase critic derivative was never intercepted")
    return len(calls)


def _host_run(request, task, host, output):
    ctx, trainer, data, latent, real = setup(request, task, host)
    shadow, scratch, _, _, _ = setup(request, task, host)
    initial = {
        k: state_digest(m.state_dict())
        for k, m in (("G", trainer.G), ("D", trainer.D), ("prior", trainer.prior))
    }
    windows, raw, seen, evidence = [], [], [], []
    step_rows = []
    targets = torch.tensor(nash.HOST_DEFINITIONS[host]["target_spec"]["means"])
    file_info = {}
    for step in range(1, probe.STEPS + 1):
        batch = nash.sample_target_for_kind(host, RESOURCES["batch_size"], data, completed_steps=step - 1)
        seen.append(state_digest(batch))
        with observe(ctx):
            g0 = trainer.G(latent)
            a = logits(trainer, real, g0)
        if step in probe.SCHEDULE:
            pre = deepcopy(ctx.state_dict())
        trainer.step(batch)
        if trainer.policy._fast is not None:
            raise ValueError("two-player probe must observe live weights")
        with observe(ctx):
            g1 = trainer.G(latent)
            b, c = logits(trainer, real, g0), logits(trainer, real, g1)
        update = {"step": step, "before": a, "critic_only": b, "after": c}
        raw.append(update)
        step_rows.append(probe.extract(update))
        if step not in probe.SCHEDULE:
            continue
        # Each challenge starts from the actual full state including optimizer
        # histories and training randomness. Check an intact replay first.
        shadow.load_state_dict(deepcopy(pre))
        scratch.step(batch)
        expected_state = state_digest(ctx.state_dict())
        if state_digest(shadow.state_dict()) != expected_state:
            raise ValueError(f"intact public step replay differs at {host}/{step}")
        shadow.load_state_dict(deepcopy(pre))
        muted_calls = suppressed_step(scratch, batch)
        d_hash = state_digest(trainer.D.state_dict())
        rng_hash = state_digest(ctx.streams.state_dict())
        if (
            state_digest(scratch.D.state_dict()) != d_hash
            or state_digest(shadow.streams.state_dict()) != rng_hash
        ):
            raise ValueError("muting generator-phase logits changed D or consumed RNG")
        with observe(shadow):
            muted = scratch.G(latent)
        fork = probe.influence(g0, g1, muted)
        row = probe.summarize(step_rows, fork)
        distance = float(torch.cdist(g1, targets).min(1).values.double().mean())
        row.update(
            step=step,
            signed_increments=step_rows,
            **fork,
            mean_distance_to_nearest_mode=distance,
            muted_backward_calls=muted_calls,
            intact_replay_sha256=expected_state,
            matched_discriminator_sha256=d_hash,
            matched_streams_sha256=rng_hash,
        )
        windows.append(row)
        evidence.append({"real": real, "before_g": g0, "after_g": g1, "muted_g": muted})
        _event("observation", task=TASK, host=host, step=step, metrics=row)
        if step in (probe.STEPS // 2, probe.STEPS):
            path = output / f"{host}-{step}.pt"
            torch.save(
                {"context": ctx.state_dict(), "latent": latent, "real": real, "seen_batches": seen.copy()}, path
            )
            file_info[path.name] = file_hash(path)
        step_rows = []
    updates = {
        "generator": _count_updates(trainer.opt_g, trainer.G.parameters()),
        "discriminator": _count_updates(trainer.opt_d, trainer.D.parameters()),
        "prior": _count_updates(trainer.opt_g, trainer.prior.parameters()),
    }
    metadata = {
        "initial": initial,
        "panel_sha256": state_digest((latent, real)),
        "seen_batches_sha256": state_digest(seen),
        "optimizer_updates": updates,
        "recipe_sha256": stable_hash(trainer.recipe.to_dict()),
        "files": file_info,
        "finite": _finite_tree(ctx.state_dict()),
        "windows": windows,
        "prior_policy": prior_policy_receipt(ctx.recipe, trainer.prior),
    }
    return ctx.receipt(), metadata, {"updates": raw, "probes": evidence, "latent": latent}


def run(request, task, output_dir, device):
    start = monotonic()
    context_for(request, task, device, root=ROOT)
    if torch.get_num_threads() != 1 or probe.controls() != EXPECTED_CONTROLS:
        raise ValueError("expected one CPU thread and passing semantic controls")
    output = Path(output_dir)
    output.mkdir(exist_ok=True, parents=True)
    hosts, raw = {}, {}
    for host in probe.HOSTS:
        applied, hosts[host], raw[host] = _host_run(request, task, host, output)
    if len({h["seen_batches_sha256"] for h in hosts.values()}) != 1:
        raise ValueError("reversed capacity arms received different training batches")
    windows = {h: v["windows"] for h, v in hosts.items()}
    points = probe.observations(windows)
    probe.draw(windows, {h: v["probes"] for h, v in raw.items()}, output / "goal.gif")
    torch.save(raw, output / "margin-panels.pt")
    main = hosts[probe.HOSTS[0]]
    evidence = dict(
        hosts=hosts,
        observations=points,
        live=points[-1],
        controls=EXPECTED_CONTROLS,
        prior_policy=main["prior_policy"],
        scoring_weights="live",
        executed_scoring_weights="live",
        panel_file_sha256=file_hash(output / "margin-panels.pt"),
        **LAW,
        actual_training_gif={"sha256": file_hash(output / "goal.gif"), "frames": len(points)},
        guards={
            "all_finite": all(h["finite"] for h in hosts.values()),
            "unintended_rng_deviations": 0,
            "optimizer_updates": main["optimizer_updates"],
        },
    )
    return {
        **applied,
        "evidence": evidence,
        "cost": {
            "completed_steps": probe.STEPS,
            "adapter_loop_seconds": monotonic() - start,
            "optimizer_updates": main["optimizer_updates"],
        },
    }
