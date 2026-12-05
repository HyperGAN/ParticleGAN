"""Independently reconstruct player work and critic causation from saved function values."""

import math
from pathlib import Path

import torch

from benchmarks.toy_audit import two_player_balance as probe

from . import two_player_balance as protocol
from .contracts import canonical, file_hash, read_json, stable_hash
from .observations import observed_contract
from .state import state_digest


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _verify_artifacts(path, evidence, task, candidate):
    names = {
        "margin-panels.pt": evidence["panel_file_sha256"],
        "goal.gif": evidence["actual_training_gif"]["sha256"],
    }
    for host in probe.HOSTS:
        names.update(evidence["hosts"][host]["files"])
    for name, digest in names.items():
        if not (path / name).is_file():
            return "INCOMPLETE", f"missing two-player witness {name}"
        if file_hash(path / name) != digest:
            return "INVALID", f"two-player artifact hash differs for {name}"
    raw = torch.load(path / "margin-panels.pt", map_location="cpu", weights_only=True)
    for host in probe.HOSTS:
        witness = raw[host]
        info = evidence["hosts"][host]
        ctx, trainer, _, latent, real = protocol.setup(
            {"candidate": candidate, "protocol": {"seed": 0}}, task, host
        )
        actual_initial = {
            k: state_digest(m.state_dict())
            for k, m in (("G", trainer.G), ("D", trainer.D), ("prior", trainer.prior))
        }
        if (
            info["initial"] != actual_initial
            or info["panel_sha256"] != state_digest((latent, real))
            or not torch.equal(witness["latent"], latent)
        ):
            return "INVALID", "two-player initialization or panel differs from independent reconstruction"
        if (
            len(witness["probes"]) != len(probe.SCHEDULE)
            or len(witness["updates"]) != probe.STEPS
            or [r["step"] for r in witness["updates"]] != list(range(1, probe.STEPS + 1))
        ):
            return "INCOMPLETE", "missing two-player raw action or counterfactual"
        last = None
        for i, row in enumerate(info["windows"]):
            panels = witness["probes"][i]
            if state_digest((witness["latent"], panels["real"])) != info["panel_sha256"]:
                return "INVALID", "fixed latent or held-out real panel changed"
            measured = []
            for r in witness["updates"][i * probe.WINDOW : (i + 1) * probe.WINDOW]:
                if last is not None and not torch.equal(last, r["before"]):
                    return "INVALID", "measured critic and generator trajectories are discontinuous"
                if not torch.equal(r["critic_only"][0], r["after"][0]):
                    return "INVALID", "G update changed fixed real logits with the same critic"
                last = r["after"]
                measured.append(probe.extract(r))
            if measured != row["signed_increments"]:
                return "INVALID", "signed work differs from the before, critic-only and coupled logit panels"
            change = probe.influence(panels["before_g"], panels["after_g"], panels["muted_g"])
            if any(row[k] != v for k, v in change.items()):
                return "INVALID", "critic influence differs from scratch and live generator outputs"
        for pos in (probe.STEPS // 2, probe.STEPS):
            ck = torch.load(path / f"{host}-{pos}.pt", map_location="cpu", weights_only=False)
            if (
                state_digest(ck["context"]) != info["windows"][pos // probe.WINDOW - 1]["intact_replay_sha256"]
                or stable_hash(ck["context"]["recipe"]) != info["recipe_sha256"]
                or state_digest((ck["latent"], ck["real"])) != info["panel_sha256"]
                or len(ck["seen_batches"]) != pos
                or pos == probe.STEPS
                and state_digest(ck["seen_batches"]) != info["seen_batches_sha256"]
            ):
                return "INVALID", "restored training state differs from the published role observations"
            ctx.load_state_dict(ck["context"])
            panel = witness["probes"][pos // probe.WINDOW - 1]
            action = witness["updates"][pos - 1]
            with protocol.observe(ctx):
                restored_g = trainer.G(latent)
                restored_logits = protocol.logits(trainer, real, restored_g)
                restored_cross = protocol.logits(trainer, real, panel["before_g"])
            if (
                not torch.equal(restored_g, panel["after_g"])
                or not torch.equal(restored_logits, action["after"])
                or not torch.equal(restored_cross, action["critic_only"])
                or state_digest(ctx.streams.state_dict())
                != info["windows"][pos // probe.WINDOW - 1]["matched_streams_sha256"]
                or state_digest(trainer.D.state_dict())
                != info["windows"][pos // probe.WINDOW - 1]["matched_discriminator_sha256"]
            ):
                return (
                    "INVALID",
                    "held-out margins or matched critic/streams differ from restored live checkpoints",
                )
    return None


def grade(task, result, *, candidate, artifact_dir):
    if artifact_dir is None or candidate is None:
        return (
            "INCOMPLETE",
            "independent two-player grading requires the attempt artifacts and selected candidate",
        )
    evidence = result["evidence"]
    applied = result.get("applied", result)
    if set(evidence.get("hosts", {})) != set(probe.HOSTS):
        return "INCOMPLETE", "both capacity orderings must be measured"
    if (
        applied["execution_path"] != "public_trainer"
        or applied["initializer"] != "deterministic_orthogonal"
        or applied["prior_contract"] != "recipe_owned_v1"
        or evidence["executed_scoring_weights"] != "live"
        or evidence["controls"] != protocol.EXPECTED_CONTROLS
    ):
        return "INVALID", "executed two-player contract or semantic controls differ"
    recipe_hash = stable_hash(applied["recipe"])
    ctx = protocol.context_for({"candidate": candidate, "protocol": {"seed": 0}}, task, "cpu")
    if stable_hash(ctx.recipe.to_dict()) != recipe_hash or canonical(ctx.prior_config) != canonical(
        applied["prior"]
    ):
        return "INVALID", "applied two-player recipe or prior differs from selected candidate"
    observed = result.get("observed_contract")
    request_path = Path(artifact_dir) / "request.json"
    if not isinstance(observed, dict) or not observed or not request_path.is_file():
        return "INCOMPLETE", "missing independent two-player worker observation or frozen attempt request"
    required = {
        "schema_version",
        "resolved_recipe",
        "initializer",
        "protocol",
        "sampling",
        "runtime",
        "compute",
        "execution",
        "evaluation",
    }
    if not required.issubset(observed):
        return "INCOMPLETE", "two-player worker observation is incomplete"
    envelope = read_json(request_path)
    frozen, job = envelope["request"], envelope["job"]
    if (
        frozen["candidate"] != candidate
        or frozen["tasks"][protocol.TASK] != task
        or observed["compute"]["backend"] != "cpu"
        or observed["compute"]["threads"] != 1
        or observed["protocol"]["seed"] != 0
    ):
        return "INVALID", "selected two-player task, candidate, seed or compute differs from the attempt"
    expected, gaps = observed_contract(
        frozen, job, protocol.TASK, result, {"runtime": observed["runtime"], "compute": observed["compute"]}
    )
    if gaps or observed != expected or result.get("observed_contract_gaps"):
        return "INVALID", "two-player worker observation conflicts with the frozen attempt or applied recipe"
    for host, item in evidence["hosts"].items():
        if item["recipe_sha256"] != recipe_hash or item["prior_policy"] != evidence["prior_policy"]:
            return "INVALID", "both trajectories require their selected recipe and prior"
        if (
            item["finite"] is not True
            or item["optimizer_updates"] != evidence["guards"]["optimizer_updates"]
            or not all(_digest(item[key]) for key in ("panel_sha256", "seen_batches_sha256"))
            or set(item["initial"]) != {"G", "D", "prior"}
            or not all(map(_digest, item["initial"].values()))
        ):
            return "INVALID", "inconsistent role updates, initialization or training evidence"
        if set(item["files"]) != {f"{host}-{s}.pt" for s in (probe.STEPS // 2, probe.STEPS)}:
            return "INCOMPLETE", "midpoint and terminal checkpoints are required"
        rows = item["windows"]
        if [r["step"] for r in rows] != probe.SCHEDULE:
            return "INCOMPLETE", "all eight four-step windows are required"
        for r in rows:
            if (
                not all(
                    _digest(r[k])
                    for k in ("intact_replay_sha256", "matched_discriminator_sha256", "matched_streams_sha256")
                )
                or type(r["muted_backward_calls"]) is not int
                or r["muted_backward_calls"] < 1
            ):
                return "INCOMPLETE", "missing observed generator-phase critic intervention or replay"
            for key in ("move_rms", "muted_difference_rms"):
                if not math.isfinite(r[key]) or r[key] < 0:
                    return "INVALID", "invalid generator panel displacement"
            ratio = r["muted_difference_rms"] / max(1e-7, r["move_rms"])
            if ratio != r["influence_fraction"] or r["movement_resolved"] is not (r["move_rms"] >= 1e-7):
                return "INVALID", "contradictory critic influence or resolution"
            expected = probe.summarize(r["signed_increments"], r)
            if any(r[k] != v or not math.isfinite(v) for k, v in expected.items()):
                return "INVALID", "two-player window disagrees with signed work increments"
    if len({h["seen_batches_sha256"] for h in evidence["hosts"].values()}) != 1:
        return "INVALID", "both hosts require the same observed target batches"
    points = probe.observations({h: i["windows"] for h, i in evidence["hosts"].items()})
    if evidence["observations"] != points or evidence["live"] != points[-1]:
        return "INVALID", "published bounds differ from worst-host balance"
    if artifact_dir is not None:
        check = _verify_artifacts(Path(artifact_dir), evidence, task, candidate)
        if check is not None:
            return check
    if any(not row["movement_resolved"] for arm in evidence["hosts"].values() for row in arm["windows"]):
        return "INCOMPLETE", "unresolved ordinary generator movement prevents causal influence grading"
    return None
