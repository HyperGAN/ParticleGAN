"""Verify both public trainers and reconstruct the fixed-query parity curve from layer RMS pairs."""
import math

from particlegan import Recipe

from .contracts import stable_hash
from .operator_parity_contract import context_for
from .state import state_digest

ARMS = {"linear", "conv1x1"}
ROLES = {"G", "D"}
LAYERS = {*(f"block_{i}" for i in range(1, 9)), "output"}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _keys(value, expected, label):
    _require(isinstance(value, dict), f"{label} must be an object")
    missing = expected - value.keys()
    if missing:
        raise KeyError(f"{label} missing {sorted(missing)}")
    _require(value.keys() == expected, f"unexpected {label} keys")
    return value


def _items(value, count, label):
    _require(isinstance(value, list), f"{label} must be a list")
    if len(value) < count:
        raise KeyError(f"incomplete {label} ({len(value)} of {count})")
    _require(len(value) == count, f"unexpected extra {label}")
    return value


def _digest(value):
    _require(isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value),
             "malformed SHA-256 identity")
    return value


def _number(value):
    _require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "expected a finite nonnegative RMS or bound")
    return value


def _same_value(value, expected, label):
    # Both values derive from the same serialized RMS pairs. Comparing exactly
    # prevents a rounded cumulative value from crossing a numerical gate.
    _require(_number(value) == expected, f"{label} disagrees with raw evidence")


def _paired(value, label):
    _keys(value, ARMS, label)
    _require(value["linear"] == value["conv1x1"], f"{label} differs across operators")
    return value["linear"]


# The original registered runtime stored both trainer recipe hashes. Portable
# regrading of that version also requires a candidate from the frozen request
# or the published source-bound candidate receipt.
ORIGINAL_RUNNER_SHA256 = "3e82ab185b657b0e0f26fc191ff041207f1a185bb03d779a17ed8ed1e0d1e6cd"


def _resolved_recipe(task, evidence, applied, candidate):
    _require(evidence["scoring_weights"] == evidence["executed_scoring_weights"] == "live",
             "both declared and executed weights must be live")
    if ("candidate_card" in applied or "candidate_card_sha256" in applied
            or task["evaluation"]["sources"]["experiments/forge/operator_parity.py"] != ORIGINAL_RUNNER_SHA256):
        card = applied["candidate_card"]
        _require(isinstance(card, dict) and isinstance(card.get("id"), str) and card["id"],
                 "malformed candidate card")
        _require(stable_hash(card) == _digest(applied["candidate_card_sha256"]), "candidate card hash differs")
        if candidate is not None:
            _require(stable_hash(candidate) == stable_hash(card), "candidate card differs from the frozen request")
        candidate = card
    if candidate is None:
        raise KeyError("original receipt requires the independently retained candidate card")

    recipe = applied["recipe"]
    if "recipe_serialized" in applied:
        _require(stable_hash(recipe) == stable_hash(applied["recipe_serialized"]), "conflicting applied recipes")
    observed = state_digest(Recipe.from_dict(recipe).to_dict())
    expected = context_for({"candidate": candidate, "protocol": {"seed": 0}}, task, "cpu").recipe
    _require(observed == state_digest(expected.to_dict()), "applied recipe differs from the resolved candidate")
    return observed


def _identities(evidence, record, count, observed_recipe):
    initial = _paired(record["initial_by_arm"], "initial state")
    _keys(initial, {"prior_sha256", "recipe_sha256", "rng_sha256"}, "initial identities")
    for value in initial.values():
        _digest(value)
    _require(initial["recipe_sha256"] == observed_recipe, "trainer recipe differs from the applied candidate recipe")
    hashes = _paired(record["batch_hashes_by_arm"], "training batches")
    for value in _items(hashes, count, "batch hashes"):
        _digest(value)
    _require(state_digest(hashes) == _digest(record["batches_sha256"]), "training batch digest disagrees")
    panel = _digest(_paired(record["query_panels_by_arm"], "fixed queries"))
    _require(panel == _digest(record["query_panels_sha256"]), "fixed panel digest disagrees")
    _digest(evidence["batch_sequence_sha256"])
    _require(record["matched_training_rng"] is True, "training RNGs did not match")
    for row in _items(record["rng_hashes_by_step"], count, "training RNG digests"):
        _digest(_paired(row, "training RNG states"))
    final = _keys(record["final_state_by_arm"], ARMS, "final arm states")
    for value in final.values():
        _digest(value)


def _checkpoint(record, step):
    _require(type(record["completed_steps"]) is int and record["completed_steps"] == step,
             f"checkpoint step disagrees with {step}")
    _require(record["schema_version"] == 1 and record["purpose"] == "provenance_only"
             and record["prerequisite_eligible"] is False, "incorrect checkpoint contract")
    _digest(record["state_sha256"])
    for value in _keys(record["trainer_state_sha256_by_arm"], ARMS, "checkpoint arm states").values():
        _digest(value)
    sha = _digest(record["sha256"])
    size = record["bytes"]
    _require(record["path"] == "provenance-state.pt" and type(size) is int and size > 0, "invalid checkpoint file")
    manifest = record["artifact_manifest"]
    files = manifest["files"]
    _require(files == {record["path"]: {"size": size, "sha256": sha}} and manifest["sha256"] == stable_hash(files)
             and manifest["file_count"] == 1 and manifest["total_bytes"] == size and manifest["schema_version"] == 1,
             "checkpoint manifest differs from its recorded file")
    names = record["named_stream_keys"]
    _require(isinstance(names, list) and names and names == sorted(set(names)), "invalid checkpoint stream names")
    for value in _keys(record["named_stream_state_sha256"], set(names), "checkpoint RNG states").values():
        _digest(value)


def _trajectory(task, evidence, record):
    steps = task["execution"]["steps"]
    policy = task["execution"]["host_definition"]
    thresholds = {name: bound for name, _, bound in task["evaluation"]["thresholds"]}
    _require(record["roles"] == ["G", "D"] and record["layers_per_role"] == len(LAYERS)
             and set(record["observed_layers"]) == LAYERS and len(record["observed_layers"]) == len(LAYERS),
             "declared hidden/output layers or players differ")
    _require(_number(record["initial_max_abs_error"]) <= policy["initial_max_abs_error"], "initial functions disagree")
    peak = {"G": 0., "D": 0.}
    worst = 0.
    points = _items(evidence["observations"], steps, "observations")
    for index, row in enumerate(_items(record["displacements"], steps, "displacements"), start=1):
        for role, layers in _keys(row, ROLES, "player displacements").items():
            for layer, pair in _keys(layers, LAYERS, f"{role} layer measurements").items():
                motion, error = map(_number, _items(pair, 2, f"{role} {layer} RMS pair"))
                peak[role] = max(peak[role], motion)
                worst = max(worst, error / max(motion, policy["reference_motion_floor"]))
        point = points[index - 1]
        _require(type(point["step"]) is int and point["step"] == index, "observation step order differs")
        _same_value(point["max_relative_step_error"], worst, "relative step error")
        _same_value(point["generator_peak_rms_step"], peak["G"], "generator step")
        _same_value(point["critic_peak_rms_step"], peak["D"], "critic step")
    _require(evidence["live"] == points[-1], "live endpoint differs from the last observation")
    _require(record["synthetic_controls_passed"] is True, "synthetic scorer controls failed")
    shuffled = max(_number(x) for x in _items(record["shuffled_step_errors"], steps, "shuffled errors"))
    _same_value(record["shuffled_reference_max_step_error"], shuffled, "shuffled control")
    if peak["G"] >= thresholds["generator_peak_rms_step"] and peak["D"] >= thresholds["critic_peak_rms_step"]:
        _require(shuffled > thresholds["max_relative_step_error"], "moving reference fails to detect shuffled queries")


def grade(task, evidence, applied, *, candidate=None):
    """Return a missing/inconsistent evidence verdict, leaving numerical thresholds to Forge."""
    try:
        steps = task["execution"]["steps"]
        record = evidence["operator_parity"]
        observed_recipe = _resolved_recipe(task, evidence, applied, candidate)
        _identities(evidence, record, steps, observed_recipe)
        _trajectory(task, evidence, record)
        midpoint, final = evidence["midpoint_checkpoint"], evidence["provenance_checkpoint"]
        _checkpoint(midpoint, steps // 2)
        _checkpoint(final, steps)
        _require(midpoint["state_sha256"] != final["state_sha256"], "duplicated midpoint and final state")
        _require(midpoint["named_stream_keys"] == final["named_stream_keys"], "checkpoint RNG set changed")
        _require(final["trainer_state_sha256_by_arm"] == record["final_state_by_arm"],
                 "final arm state digests differ from checkpoint identities")
        guards = evidence["guards"]
        aux = _keys(guards["aux_trainers"], {"conv1x1"}, "auxiliary trainers")["conv1x1"]
        for arm in (guards, aux):
            _require(type(arm["completed_steps"]) is int and arm["completed_steps"] == steps,
                     "trainer completion disagrees with the last observation")
        for audit in _items(evidence["rng_audits"], steps, "RNG audits"):
            _require(type(audit["unintended_rng_deviations"]) is int and audit["unintended_rng_deviations"] == 0
                     and audit["unintended_streams"] == [] and audit["changed_streams"] == [],
                     "fixed-panel evaluation changed RNG state")
        media = evidence["actual_training_gif"]
        _digest(media["sha256"])
        _require(type(media["frames"]) is int and media["frames"] == steps, "training GIF frame count differs")
    except KeyError as error:
        return "INCOMPLETE", f"missing operator parity evidence: {error}"
    except (ValueError, TypeError, AttributeError, OverflowError) as error:
        return "INVALID", f"inconsistent operator parity evidence: {error}"
    return None
