"""Apply a conditional posterior measurement to the unchanged categorical VAE host."""
from pathlib import Path
import hashlib
import json
import re
import time

from benchmarks.toy_audit import encoder_posterior_odds as measure
from . import model_toy_adapter
from .contracts import atomic_json, file_hash, read_json
from .sampling import POSTERIOR_PAIRS, executed_receipt

KIND = "encoder_posterior_odds"
TASK = "cap_encoder_posterior_odds"
PARENT = "configs/forge/tasks/model_vae_categorical.json"
SCORER = "benchmarks/toy_audit/encoder_posterior_odds.py"
ADAPTER = "experiments/forge/encoder_posterior_odds.py"
THRESHOLDS = [[f"{arm}_mean_tv", "<=", measure.MAX_TV] for arm in measure.ARMS]


def validate_declaration(task):
    """Check the stored protocol without consulting the caller's checkout."""
    evaluation = task["evaluation"]
    if task["id"] != TASK or task["adapter"] != "public_api_model_toy":
        raise ValueError("posterior odds require the categorical VAE adapter")
    if not {PARENT, SCORER, ADAPTER}.issubset(evaluation["sources"]):
        raise ValueError("posterior odds source binding is incomplete")
    expected = {
        "kind": KIND, "eval_samples": measure.PAIRS, "observations": 24,
        "minimum_stable_checks": 5, "scoring_weights": "live", "thresholds": THRESHOLDS,
        "guards": {"finite_state": True, "rng_isolation": True, "exact_optimizer_updates": True,
                   "mechanism_exercised": True, "optimizer_roles": ["encoder", "generator", "prior", "discriminator"]},
        "eligibility": {"different_rows_oracle_departure_min": measure.MIN_DEPARTURE,
                        "different_rows_ambiguous_count_min": measure.MIN_AMBIGUOUS},
        **executed_receipt(POSTERIOR_PAIRS, eval_output_noise="clean"),
    }
    if {k: v for k, v in evaluation.items() if k != "sources"} != expected:
        raise ValueError("posterior odds evaluation differs from its measured protocol")


def training_task(task, root=None):
    """Validate the overlay before delegating the original training recipe and host."""
    validate_declaration(task)
    root = Path(root or Path(__file__).resolve().parents[2])
    parent = read_json(root / PARENT)
    if (task["id"] != TASK or task["adapter"] != parent["adapter"]
            or any(task[k] != parent[k] for k in ("execution", "task_cohort", "resources",
                                                  "requires_capabilities", "dependencies"))):
        raise ValueError("posterior odds require the unchanged categorical VAE training contract")
    evaluation = task["evaluation"]
    sources = evaluation["sources"]
    # The frozen worker must carry both the unchanged training declaration and
    # the new measuring code. A different scorer requires a new evidence key.
    if (set(sources) != set(parent["evaluation"]["sources"]) | {PARENT, SCORER, ADAPTER}
            or any(sources[k] != v for k, v in parent["evaluation"]["sources"].items())
            or any(sources[path] != file_hash(root / path) for path in (PARENT, SCORER, ADAPTER))):
        raise ValueError("posterior odds source binding differs")
    model_toy_adapter.validate_task(parent, root=root)
    return parent


def preflight(task, candidate, *, root=None):
    try:
        parent = training_task(task, root)
    except (KeyError, ValueError, OSError) as error:
        return [str(error)]
    return model_toy_adapter.preflight(parent, candidate, root=root)


def flatten(row):
    return {"step": row["step"], **{f"{arm}_{key}": value for arm in measure.ARMS
                                  for key, value in row[arm].items()}}


def run(request, task, output, device):
    parent = training_task(task)
    output = Path(output)
    base = output / "categorical-vae"
    training = model_toy_adapter.run(request, parent, base, device)
    start = time.monotonic()
    observations, receipt = measure.replay(base, output)
    elapsed = time.monotonic() - start
    curve = [flatten(row) for row in observations]
    evidence = dict(training["evidence"], observations=curve, live=curve[-1], scoring_weights="live",
                    pair_count=measure.PAIRS, scorer_sha256=receipt["scorer_sha256"],
                    posterior_readout=receipt, posterior_readout_sha256=file_hash(output / "receipt.json"),
                    posterior_checkpoint_hashes=receipt["checkpoint_hashes"],
                    original_api_verdict=receipt["original_api_verdict"],
                    original_api_receipt_sha256=receipt["api_sha256"],
                    artifact_root=str(output.resolve()),
                    actual_training_gif={"path": str((output / "goal.gif").resolve()), "relative_path": "goal.gif",
                                         "sha256": receipt["gif_sha256"]})
    # Keep the source grade only against its own case, outside the new gate.
    evidence.pop("api_run_verdict")
    evidence.update(executed_receipt(POSTERIOR_PAIRS, eval_output_noise="clean"))
    result = dict(training, scope="research_diagnostic", evidence=evidence,
                  cost={**training["cost"], "posterior_eval_seconds": elapsed,
                        "adapter_loop_seconds": training["cost"]["adapter_loop_seconds"] + elapsed})
    atomic_json(output / "adapter-receipt.json", result)
    return result


def grade(task, evidence):
    from .views import _stretch_thresholds, _verdict, _curve
    hashes = evidence.get("posterior_checkpoint_hashes")
    if (not isinstance(hashes, list) or len(hashes) != len(measure.STEPS)
            or any(not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
            or evidence.get("scorer_sha256") != task["evaluation"]["sources"][SCORER]
            or evidence.get("pair_count") != measure.PAIRS):
        return _verdict("INCOMPLETE", "missing source-bound paired checkpoint measurements")
    checks = evidence.get("observation_checkpoints", [])
    if (not isinstance(checks, list) or any(not isinstance(c, dict) for c in checks)
            or [c.get("step") for c in checks] != measure.STEPS
            or [c.get("sha256") for c in checks] != hashes or len(set(hashes)) != len(hashes)):
        return _verdict("INVALID", "posterior hashes differ from the ordered VAE checkpoints")
    report = evidence.get("posterior_readout")
    if not isinstance(report, dict):
        return _verdict("INCOMPLETE", "missing compact posterior readout")
    payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    if evidence.get("posterior_readout_sha256") != hashlib.sha256(payload).hexdigest():
        return _verdict("INVALID", "compact posterior readout digest differs")
    api_sha = evidence.get("api_receipt_sha256")
    media = evidence.get("actual_training_gif", {})
    if (not isinstance(api_sha, str) or not re.fullmatch("[0-9a-f]{64}", api_sha)
            or api_sha != evidence.get("original_api_receipt_sha256") or api_sha != report.get("api_sha256")
            or not re.fullmatch("[0-9a-f]{64}", str(report.get("training_batch_sha256")))
            or report.get("training_batch_sha256") != evidence.get("batch_sequence_sha256")
            or not re.fullmatch("[0-9a-f]{40}", str(report.get("source_commit")))
            or report.get("source_commit") != evidence.get("source", {}).get("commit")
            or report.get("scorer_sha256") != evidence["scorer_sha256"]
            or report.get("sampling_law") != POSTERIOR_PAIRS or report.get("pairs_per_arm") != measure.PAIRS
            or report.get("checkpoint_hashes") != hashes
            or not isinstance(media, dict) or not isinstance(media.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", media["sha256"]) or media["sha256"] != report.get("gif_sha256")):
        return _verdict("INVALID", "source, model, sampling or media identity differs from the posterior readout")
    # The portable relative name is fixed by the renderer. Replay may point
    # artifact_root at a verified copy after relocating the original run.
    if media.get("relative_path", "goal.gif") != "goal.gif":
        return _verdict("INVALID", "unexpected posterior GIF relative path")
    media_root = evidence.get("artifact_root")
    gif = Path(media_root) / "goal.gif" if media_root else Path(media.get("path") or "")
    if not gif.is_file():
        return _verdict("INCOMPLETE", "posterior training GIF unavailable")
    if file_hash(gif) != media["sha256"]:
        return _verdict("INVALID", "posterior training GIF bytes differ from their receipt")
    points = evidence.get("observations")
    keys = [[f"{arm}_{key}", "", 0] for arm in measure.ARMS
            for key in ("mean_tv", "oracle_departure", "ambiguous_count")]
    if not isinstance(points, list) or [p.get("step") for p in points if isinstance(p, dict)] != measure.STEPS:
        return _verdict("INCOMPLETE", "the full categorical VAE checkpoint schedule is required")
    _curve(points, keys, expected=measure.STEPS)
    for p in points:
        for arm in measure.ARMS:
            count = p[f"{arm}_ambiguous_count"]
            if (type(count) is not int or not 0 <= count <= measure.PAIRS
                    or not 0 <= p[f"{arm}_mean_tv"] <= 1
                    or not 0 <= p[f"{arm}_oracle_departure"] <= 0.5):
                return _verdict("INVALID", "invalid posterior error, count or oracle departure")
        # Both are mean(abs(p_star - .5)) on exactly the same double array.
        if p["same_row_mean_tv"] != p["same_row_oracle_departure"]:
            return _verdict("INVALID", "same-row encoder odds must equal one half")
    if [flatten(row) for row in report.get("terminal_observations", [])] != points[-5:]:
        return _verdict("INVALID", "derived terminal posterior readout differs from measured curve")
    if evidence.get("live") != points[-1]:
        return _verdict("INVALID", "final posterior metrics differ from the last checkpoint")
    eligibility = task["evaluation"]["eligibility"]
    if any(p["different_rows_oracle_departure"] < eligibility["different_rows_oracle_departure_min"]
           or p["different_rows_ambiguous_count"] < eligibility["different_rows_ambiguous_count_min"]
           for p in points[-5:]):
        return _verdict("BLOCKED", "insufficient posterior contrast or ambiguous pairs in the terminal suffix",
                        metrics=points[-1], diagnostic_verdict="INCONCLUSIVE")
    return _stretch_thresholds(task, evidence)
