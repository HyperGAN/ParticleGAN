"""Independently reconstruct live functions and tangents from every saved model state."""
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, jvp

from benchmarks.toy_audit import functional_trust_trajectory as probe

from .contracts import file_hash, stable_hash
from .functional_trust_trajectory import build, panels
from .mechanisms import mechanism_blockers
from .priors import expected_prior_updates
from .state import state_digest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _saved(path, receipt, step):
    if not path.is_file():
        raise FileNotFoundError(path)
    require(receipt["completed_steps"] == step and receipt["sha256"] == file_hash(path),
            "checkpoint step or file identity differs")
    state = torch.load(path, weights_only=True, map_location="cpu")
    require(state_digest(state) == receipt["state_sha256"], "checkpoint state identity differs")
    require(state_digest(state["streams"]) == state_digest(state["context"]["streams"]),
            "checkpoint context and named RNG state disagree")
    return state


def _outputs(networks, queries):
    with torch.no_grad():
        g, d = (net(x) for net, x in zip(networks, queries))
        return torch.column_stack([g, *d.flatten().split(probe.QUERIES)]).double().numpy()


def _replay_models(networks, queries, trajectory, impulse, outputs, tangent):
    start = [{k: v.clone() for k, v in net.state_dict().items()} for net in networks]
    if impulse != "baseline":
        slot = int(impulse.startswith("d"))
        # Obtain the named output bias independently of the worker's module search.
        name = [k for k in start[slot] if k.endswith(".bias")][-1]
        start[slot][name][int(impulse.startswith("gy"))] += probe.EPSILON * (-1 if impulse.endswith("-") else 1)
    snapshots = trajectory["snapshots"]
    require(len(snapshots) == 9 and state_digest(start) == state_digest(snapshots[0]),
            "injected sign, coordinate, magnitude or untouched model differs from the warm checkpoint")
    for i, weights in enumerate(snapshots):
        for net, state in zip(networks, weights):
            net.load_state_dict(state)
        require(np.array_equal(_outputs(networks, queries), outputs[i]), "saved live query outputs differ")
        if impulse == "baseline" and i < probe.HORIZON:
            slopes = []
            for slot, (net, x) in enumerate(zip(networks, queries)):
                p = dict(net.named_parameters())
                delta = {k: snapshots[i + 1][slot][k] - v.detach() for k, v in p.items()}
                _, derivative = jvp(lambda params, model=net, query=x: functional_call(model, params, (query,)), (p,), (delta,))
                slopes.append(derivative.detach())
            packed = torch.column_stack([slopes[0], *slopes[1].flatten().split(probe.QUERIES)])
            require(np.array_equal(packed.double().numpy(), tangent[i]), "one-step tangent differs from saved weight step")


def _check(task, evidence, applied, candidate, directory, observed):
    if candidate is None:
        raise KeyError("independently selected candidate")
    if directory is None:
        directory = evidence["artifact_root"]
    directory = Path(directory)
    require(evidence["executed_scoring_weights"] == evidence["scoring_weights"] == "live", "live serving required")
    require(stable_hash(candidate) == stable_hash(applied["candidate_card"]), "executed candidate differs")
    if not observed:
        raise KeyError("worker-observed execution contract")
    require(stable_hash(observed["resolved_recipe"]) == stable_hash(applied["recipe"]), "worker-observed recipe differs")
    compute = observed["compute"]
    require(observed["protocol"]["seed"] == applied["rng"]["seed"] == 0
            and observed["initializer"] == applied["initializer"] == "deterministic_orthogonal"
            and compute["backend"] == "cpu" and compute["threads"] == 1 and compute["deterministic"] is True
            and compute["tf32"] is False, "worker-observed initialization, seed or CPU execution differs")
    require(observed["execution"] == task["execution"] and observed["evaluation"] == task["evaluation"]
            and observed["sampling"] == {key: evidence[key] for key in ("sampling_contract_version", "sampling_law", "eval_output_noise", "scoring_weights")},
            "worker-observed task, evaluator or sampling differs")
    request = {"candidate": candidate, "protocol": observed["protocol"]}
    witness = directory / "functional-responses.npz"
    receipt = evidence["witness"]
    require(receipt["name"] == witness.name and file_hash(witness) == receipt["sha256"], "trajectory witness differs")
    media = evidence["actual_training_gif"]
    require(file_hash(directory / "goal.gif") == media["sha256"] and media["frames"] == 8, "training GIF differs")
    with np.load(witness, allow_pickle=False) as data:
        outputs, slopes = data["outputs"], data["jvp"]
    expected, *_ = probe.score(outputs, slopes)
    require(expected == evidence["observations"] and expected[-1] == evidence["live"], "trajectory grades disagree")
    require(probe.controls() == evidence["controls"] == probe.EXPECTED_CONTROLS, "semantic controls differ")
    require(set(evidence["cohorts"]) == {"64", "256"}, "incomplete width contrast")
    prior_updates = expected_prior_updates(task, evidence, 10)
    first_width = None
    for wi, width in enumerate(probe.WIDTHS):
        ctx, trainer = build(request, task, width)
        recipe = stable_hash(ctx.recipe.to_dict())
        require(stable_hash(applied["recipe"]) == recipe, "applied recipe differs from selected candidate")
        queries = panels(ctx, trainer)
        cohort = evidence["cohorts"][str(width)]
        initial = {key: state_digest(getattr(trainer, key).state_dict()) for key in ("G", "D", "prior")}
        require(initial == cohort["initial"], "initial models or prior differ from task construction")
        warm = _saved(directory / str(width) / "warm/provenance/provenance-state.pt", cohort["warm"], 2)
        require(state_digest(queries) == state_digest(warm["queries"]), "fixed initial prior or target queries differ")
        arms = cohort["arms"]
        require(set(arms) == set(probe.IMPULSES), "incomplete signed impulse bank")
        base = arms["baseline"]
        if first_width is not None:
            require(base["batches"] == first_width["batches"] and base["rng_positions"] == first_width["rng_positions"],
                    "training data or noise differs between widths")
        first_width = base
        require(len(base["batches"]) == 10 and len(base["rng_positions"]) == 9, "incomplete RNG or data trajectory")
        for ai, arm in enumerate(probe.IMPULSES):
            row = arms[arm]
            require(row["batches"] == base["batches"] and row["rng_positions"] == base["rng_positions"],
                    "training batches or streams differ between perturbations")
            require(row["recipe_sha256"] == recipe and row["queries_sha256"] == state_digest(queries),
                    "arm recipe or input panel differs")
            guards = row["guards"]
            require(guards["hooks_exercised"] and not mechanism_blockers(guards["mechanism_audit"])
                    and guards["completed_steps"] == 10
                    and guards["optimizer_updates"] == {"generator": 10, "discriminator": 10, "prior": prior_updates},
                    "arm did not execute the declared recipe or optimizer updates")
            path = directory / str(width) / arm / "provenance/provenance-state.pt"
            saved = _saved(path, row["checkpoint"], 10)
            require(saved["arm"] == arm and saved["batches"] == row["batches"] and saved["rng_positions"] == row["rng_positions"]
                    and state_digest(saved["queries"]) == row["queries_sha256"], "arm evidence and checkpoint disagree")
            ctx.load_state_dict(saved["context"])
            networks = (trainer.G, trainer.D)
            require(state_digest([n.state_dict() for n in networks]) == state_digest(saved["snapshots"][-1]),
                    "terminal models differ from the complete trainer checkpoint")
            ctx.load_state_dict(warm["context"])
            _replay_models(networks, queries, saved, arm, outputs[wi, ai], slopes[wi])


def grade(task, evidence, applied, *, candidate, artifact_dir, observed):
    try:
        _check(task, evidence, applied, candidate, artifact_dir, observed)
    except (FileNotFoundError, KeyError) as exc:
        return "INCOMPLETE", f"missing functional trust evidence: {exc}"
    except (OSError, ValueError, RuntimeError, TypeError, IndexError, AttributeError) as exc:
        return "INVALID", str(exc)
    return None
