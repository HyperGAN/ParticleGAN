"""Paired functional updates of the public Linear and Conv2d 1x1 residual twins."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import torch

from benchmarks.toy_audit import api_aligned_laws_45 as host
from benchmarks.toy_audit.api_run import render_gif
from experiments.forge.state import state_digest
from particlegan import get_recipe

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "reports/forge/law4-observable-controls/operator_parity_protocol.json"


def feature_panel(model, queries):
    """Observe actual block and head outputs during an ordinary live forward."""
    features = {}

    def capture(name):
        def hook(_module, _args, result):
            features[name] = result.detach().reshape(len(queries), -1).clone()
        return hook

    was_training = model.training
    with ExitStack() as stack, torch.no_grad():
        model.eval()
        stack.callback(model.train, was_training)
        for index, block in enumerate(model.blocks):
            stack.enter_context(block.register_forward_hook(capture(f"block_{index + 1}")))
        features["output"] = model(queries).detach().reshape(len(queries), -1).clone()
    return features


def observe(fixture, queries):
    return {
        arm: {role: feature_panel(getattr(trainer, role), points) for role, points in queries.items()}
        for arm, trainer in (("linear", fixture.trainer), ("conv", fixture.aux_trainers["conv1x1"]))
    }


def step_error(linear_before, linear_after, conv_before, conv_after):
    panels = (linear_before, linear_after, conv_before, conv_after)
    if any(p.shape != linear_before.shape or p.numel() == 0 or not torch.isfinite(p).all() for p in panels):
        raise ValueError("invalid corresponding feature panels")
    linear = linear_after.double() - linear_before.double()
    conv = conv_after.double() - conv_before.double()
    motion = linear.square().mean().sqrt().item()
    difference = (conv - linear).square().mean().sqrt().item()
    return difference / max(motion, 1e-6), motion


def semantic_controls(tolerance):
    a = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    b = a + a.square()
    matched, _ = step_error(a, b, a, b)
    wrong, _ = step_error(a, b, a.roll(1, 0), b.roll(1, 0))
    try:
        step_error(a, b, a, b * float("nan"))
    except ValueError:
        return matched <= tolerance < wrong
    return False


def new_fixture(protocol):
    return host.build_case(protocol["task_fixture"], seed=protocol["seed"], device="cpu",
                           recipe_name=protocol["recipe"], max_steps=protocol["steps"])


def run(output):
    protocol = json.loads(PROTOCOL.read_text())
    torch.set_num_threads(protocol["threads"])
    torch.use_deterministic_algorithms(True)
    tolerance = protocol["max_relative_step_error"]
    if not semantic_controls(tolerance):
        raise ValueError("paired scorer controls failed before training")
    fixture = new_fixture(protocol)
    output.mkdir(parents=True, exist_ok=True)
    # Saving queries and their consumed RNG states makes the observer replayable.
    rngs = {key: torch.Generator().manual_seed(seed) for key, seed in protocol["eval_rng"].items()}
    with torch.no_grad():
        latents, _ = fixture.trainer.prior.sample(protocol["eval_size"], generator=rngs["prior_indices"],
                                                  noise_generator=rngs["prior_noise"])
    queries = {"G": latents, "D": host.sample_resbn32_target(protocol["eval_size"], rngs["target"])}
    previous = observe(fixture, queries)
    initial_error = max((lin - previous["conv"][role][key]).abs().max().item()
                        for role, layers in previous["linear"].items() for key, lin in layers.items())
    initial_state = fixture.state_dict()
    twin_state = initial_state["aux_trainers"]["conv1x1"]
    starts_match = all(state_digest(initial_state["trainer"][key]) == state_digest(twin_state[key])
                       for key in ("recipe", "streams"))
    starts_match &= state_digest(fixture.trainer.prior.state_dict()) == state_digest(
        fixture.aux_trainers["conv1x1"].prior.state_dict())
    if not starts_match or initial_error > protocol["initial_max_abs_error"]:
        raise ValueError(f"INVALID initial conditions: matching prior/recipe/streams={starts_match}, error={initial_error}")

    checkpoint = output / "operator_parity_checkpoint.pt"
    peak_motion = {"D": 0.0, "G": 0.0}
    worst = {"step_error": -1.0}
    shuffled_error = 0.0
    frames = []
    step_errors = []
    for step in range(1, protocol["steps"] + 1):
        fixture.step()
        current = observe(fixture, queries)
        step_peak = 0.0
        for role, layers in current["linear"].items():
            for name, linear in layers.items():
                before = previous["linear"][role][name]
                value, motion = step_error(before, linear, previous["conv"][role][name], current["conv"][role][name])
                if value > worst["step_error"]:
                    worst = {"step": step, "player": role, "feature": name, "step_error": value}
                peak_motion[role] = max(peak_motion[role], motion)
                step_peak = max(step_peak, value)
                # Same multiset of outcomes and increments, deliberately wrong query correspondence.
                damaged, _ = step_error(before, linear, before.roll(1, 0), linear.roll(1, 0))
                shuffled_error = max(shuffled_error, damaged)
        step_errors.append(step_peak)
        ref = current["linear"]["G"]["output"] - previous["linear"]["G"]["output"]
        conv = current["conv"]["G"]["output"] - previous["conv"]["G"]["output"]
        frames.append({"step": step, "passed": step_peak <= tolerance, "metrics": {"max_relative_error": step_peak},
                       "views": [{"kind": "scatter", "title": "G output change on identical latent queries",
                                  "target": ref[:, :2], "samples": conv[:, :2],
                                  "xlabel": "Coordinate 1", "ylabel": "Coordinate 2",
                                  "caption": "Gray: Linear reference. Red: Conv2d twin. Gate covers G, D and all residual blocks."}]})
        print(f"update {step}/{protocol['steps']} maximum relative error {step_peak:.6g}", flush=True)
        if step == protocol["checkpoint_step"]:
            torch.save({"fixture": fixture.state_dict(), "queries": queries,
                        "eval_rng": {k: v.get_state() for k, v in rngs.items()},
                        "protocol_sha256": sha256(PROTOCOL.read_bytes()).hexdigest(),
                        "previous_features": current}, checkpoint)
        previous = current

    final_state = state_digest(fixture.state_dict())
    restored = new_fixture(protocol)
    saved = torch.load(checkpoint, weights_only=False, map_location="cpu")
    restored.load_state_dict(saved["fixture"])
    replay = observe(restored, saved["queries"])
    if state_digest(replay) != state_digest(saved["previous_features"]):
        raise ValueError("INVALID checkpoint feature restoration")
    for step in range(protocol["checkpoint_step"] + 1, protocol["steps"] + 1):
        restored.step()
        replay = observe(restored, saved["queries"])
    if final_state != state_digest(restored.state_dict()) or state_digest(previous) != state_digest(replay):
        raise ValueError("INVALID continuation of paired public trainers")
    if shuffled_error <= tolerance:
        raise ValueError("INVALID observed same-marginal control")

    passed = worst["step_error"] <= tolerance and min(peak_motion.values()) >= protocol["min_role_peak_linear_rms_step"]
    status = "PASS" if passed else "FAIL"
    gif = output / "operator_parity.gif"
    render_gif({"id": protocol["id"], "goal": protocol["question"], "default_steps": protocol["steps"]},
               frames, gif, full_budget=True, requested_steps=protocol["steps"], final_verdict=status)
    recipe = fixture.recipe.to_dict()
    preset = get_recipe(protocol["recipe"]).to_dict()
    result = {
        "protocol": protocol["id"], "status": status, "scope": protocol["scope"], "base_commit": protocol["base_commit"],
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
                          for path in (PROTOCOL, Path(__file__).resolve(), Path(host.__file__).resolve())},
        "torch": str(torch.__version__), "device": "cpu", "dtype": str(latents.dtype),
        "recipe_preset": protocol["recipe"], "resolved_recipe_sha256": state_digest(recipe),
        "resolved_changes_from_preset": {k: v for k, v in recipe.items() if v != preset[k]},
        "prior_type": type(fixture.trainer.prior).__name__, "query_panels_sha256": state_digest(queries),
        "training_batches_sha256": fixture.batch_sequence_sha256, "initial_function_max_abs_error": initial_error,
        "initial_prior_recipe_stream_match": bool(starts_match), "max_step_error_by_update": step_errors,
        "worst": worst, "peak_reference_rms_change": peak_motion, "shuffled_reference_max_step_error": shuffled_error,
        "exact_checkpoint_continuation": True, "final_state_sha256": final_state,
        "gif_sha256": sha256(gif.read_bytes()).hexdigest(),
    }
    (output / "operator_parity_result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/law4-observable-controls/operator")
    print(run(parser.parse_args().output)["status"])
