"""Read-only replay of one frozen 16-hidden-layer valley critic on its terminal checkpoint."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

PROTOCOL = Path(__file__).resolve().parents[2] / "reports/forge/law4-observable-controls/deep_spectral_protocol.json"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_source(root, manifest):
    # Running this as a script in a fresh process keeps the training package's
    # imports together, including the public sampler and its dependent modules.
    for name, mod in tuple(sys.modules.items()):
        if name.split(".", 1)[0] in {"particlegan", "benchmarks", "experiments", "lib"}:
            filename = getattr(mod, "__file__", None)
            if filename and filename.endswith(".py"):
                path = Path(filename).resolve()
                rel = path.relative_to(root).as_posix()
                if sha256(path) != manifest.get(rel):
                    raise ValueError(f"training source mismatch for {rel}")


def run(attempt_dir, source_root):
    started = time.monotonic()
    protocol = json.loads(PROTOCOL.read_text())
    for name, expected in protocol["file_sha256"].items():
        if sha256(attempt_dir / name) != expected:
            raise ValueError(f"archived attempt artifact mismatch for {name}")
    request = json.loads((attempt_dir / "request.json").read_text())["request"]
    source = request["source"]
    if (source["digest"] != protocol["training_source_digest"]
            or request["candidate_revision"] != protocol["candidate_revision"]):
        raise ValueError("archived source or candidate identity mismatch")

    root = source_root.resolve()
    sys.path.insert(0, str(root))
    from benchmarks.toy_audit import api_aligned_laws_v3 as host
    from experiments.forge.aligned_laws_v3_adapter import aligned_laws_v3_context

    task_id = protocol["task"]
    torch.set_num_threads(protocol["torch_threads"])
    checkpoint = torch.load(attempt_dir / "state.pt", map_location="cpu", weights_only=True)["fixture"]
    context = aligned_laws_v3_context(request, request["tasks"][task_id], "cpu", root=root)
    fixture = host.build_case(task_id, seed=protocol["training_seed"], components=context, device="cpu")
    trainer = fixture.trainer
    if (fixture.recipe.to_dict() != checkpoint["recipe_signature"] or fixture.task_id != checkpoint["task_id"]
            or checkpoint["seed"] != protocol["training_seed"]
            or checkpoint["trainer"]["completed_steps"] != protocol["training_steps"]):
        raise ValueError("checkpoint task, budget, seed or recipe mismatch")
    # Restore exactly the live inference weights. No optimizer, training RNG,
    # EMA parameter or previous AUC history is needed for this observation.
    for key in ("G", "D", "prior"):
        getattr(trainer, key).load_state_dict(checkpoint["trainer"]["models"][key], strict=True)
    fixture.valley_arm.D.load_state_dict(checkpoint["valley_arm"]["D"], strict=True)
    trainer.completed_steps = protocol["training_steps"]
    eval_seed = protocol["eval_seed"]
    stream = torch.Generator().manual_seed(host._seed_int(f"{task_id}:eval:z", eval_seed))
    samples = trainer.sample(protocol["eval_samples"], output_noise=False, ema=False, generator=stream)
    main_auc = fixture._eval_main_critic_auc(eval_seed)

    layer = fixture.valley_arm.D.get_submodule(protocol["layer"].removeprefix("valley_arm.D."))
    original = layer.weight.detach().double().clone()
    left, singular, right = torch.linalg.svd(original, full_matrices=False)
    index = protocol["mode_rank_one_based"] - 1
    direction = right[index]
    relative_gain = float((original @ direction).norm())
    if original.shape != (64, 64) or relative_gain <= 0:
        raise ValueError("incompatible hidden layer or unmeasurable original direction")
    rows = {}
    try:
        for arm, removed in (("original", None), ("rank48_removed", index), ("rank1_removed", 0)):
            if removed is not None:
                delta = singular[removed] * torch.outer(left[:, removed], right[removed])
                with torch.no_grad():
                    layer.weight.copy_(original - delta)
            weight = layer.weight.detach().double()
            difference = weight - original
            leakage = difference - torch.outer(difference @ direction, direction)
            obs = host.score_fl_law4_cond_swap_deep_critic_v3(
                samples, valley_arm_critic_auc=fixture.valley_arm.eval_valley_auc(eval_seed),
                main_arm_critic_valley_auc=main_auc,
            )
            rows[arm] = {
                "rotated_gain": float((weight @ direction).norm()),
                "rotated_gain_ratio": float((weight @ direction).norm()) / relative_gain,
                "orthogonal_leakage_relative_frobenius": float(leakage.norm() / original.norm()),
                "original_observation_passed": obs["passed"], "metrics": obs["metrics"],
            }
    finally:
        with torch.no_grad():
            layer.weight.copy_(original)

    verify_source(root, source["files"])
    gates = protocol["gates"]
    base, removed, off_basis = rows["original"], rows["rank48_removed"], rows["rank1_removed"]
    coordinate = float(direction.square().max())
    checks = {
        "original_rotated_gain": base["rotated_gain_ratio"] >= gates["baseline_gain_ratio_min"],
        "rank48_damage_detected": removed["rotated_gain_ratio"] <= gates["rank48_damage_gain_ratio_max"],
        "off_basis_preserved": gates["rank1_control_gain_ratio_min"] <= off_basis["rotated_gain_ratio"] <= gates["rank1_control_gain_ratio_max"],
        "rotated_from_coordinate_axes": coordinate <= gates["max_squared_coordinate_max"],
        "rank48_projector_selective": removed["orthogonal_leakage_relative_frobenius"] <= gates["rank48_damage_orthogonal_leakage_max"],
        "existing_gates_accept_damage": base["original_observation_passed"] and removed["original_observation_passed"],
    }
    elapsed = time.monotonic() - started
    historic = json.loads((attempt_dir / "graded-result.json").read_text())["grades"][task_id]
    return {
        "scope": protocol["scope"], "attempt_id": protocol["attempt_id"], "new_training_updates": 0,
        "protocol_sha256": sha256(PROTOCOL), "evaluator_sha256": sha256(Path(__file__)),
        "training_source_commit": source["origin_commit"], "training_source_digest": source["digest"],
        "candidate_revision": request["candidate_revision"], "task": task_id,
        "training_steps": trainer.completed_steps, "replay_device": "cpu", "torch": str(torch.__version__),
        "source_gate_status": historic["gate_status"], "source_metrics": historic["metrics"],
        "live_cpu_samples_sha256": hashlib.sha256(samples.contiguous().numpy().tobytes()).hexdigest(),
        "max_squared_coordinate_v48": coordinate, "sigma48_over_sigma1": float(singular[index] / singular[0]),
        "nearest_relative_singular_gap": float(min(singular[index-1] - singular[index], singular[index] - singular[index+1]) / singular[index]),
        "arms": rows, "checks": checks, "elapsed_seconds": round(elapsed, 3),
        "status": "TIMEOUT" if elapsed > protocol["cpu_budget_seconds"] else ("PASS" if all(checks.values()) else "FAIL"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    result = run(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2, allow_nan=False))
