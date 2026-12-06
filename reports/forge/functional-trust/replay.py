"""Regrade one original attempt and verify continuation of its largest measured response."""
import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from benchmarks.toy_audit import functional_trust_trajectory as probe
from experiments.forge.contracts import file_hash
from experiments.forge.functional_trust_trajectory import build, inject, train_step
from experiments.forge.operator_parity import _audit_step
from experiments.forge.state import state_digest
from experiments.forge.views import grade_result


def replay(directory):
    request = json.loads((directory / "request.json").read_text())["request"]
    task = request["tasks"][probe.ID]
    card = request["candidate"]
    raw = json.loads((directory / "raw-result.json").read_text())
    def grade(record, candidate=card):
        return grade_result(task, record, candidate=candidate, artifact_dir=directory)["status"]

    grade_now = grade(raw)
    changed = deepcopy(raw)
    changed["observed_contract"]["resolved_recipe"]["prior_lr_mult"] = 997.
    damaged_recipe = grade(changed)
    changed = deepcopy(raw)
    changed["evidence"]["executed_scoring_weights"] = "ema"
    damaged_serving = grade(changed)
    changed = deepcopy(raw)
    del changed["observed_contract"]
    missing_observation = grade(changed)
    changed = deepcopy(raw)
    changed["evidence"]["live"]["peak_impulse_gain"] = 1.
    inaccurate_grade = grade(changed)
    if (grade_now, damaged_recipe, damaged_serving, missing_observation, inaccurate_grade) != (
            "FAIL", "INVALID", "INVALID", "INCOMPLETE", "INVALID"):
        raise ValueError("inconsistent regrade or damaged-receipt control")

    with np.load(directory / "functional-responses.npz", allow_pickle=False) as data:
        _, gains, _, _ = probe.score(data["outputs"], data["jvp"])
    wi, ai, h, stratum = np.unravel_index(gains.argmax(), gains.shape)
    width, arm = probe.WIDTHS[wi], probe.IMPULSES[ai + 1]
    work = directory / str(width)
    warm = torch.load(work / "warm/provenance/provenance-state.pt", weights_only=True)
    final = torch.load(work / arm / "provenance/provenance-state.pt", weights_only=True)
    ctx, trainer = build(request, task, width)
    ctx.load_state_dict(warm["context"])
    inject(trainer, arm)
    batches = []
    _audit_step(trainer, batches)
    for _ in range(probe.HORIZON):
        train_step(trainer, ctx)
    resumed = state_digest(ctx.state_dict())
    if resumed != state_digest(final["context"]) or batches != final["batches"][probe.WARMUP:]:
        raise ValueError("fresh-process continuation differs from the measured trajectory")
    return {"original_live_metrics": raw["evidence"]["live"], "independent_regrade": grade_now,
            "changed_worker_recipe": damaged_recipe, "changed_serving": damaged_serving,
            "missing_worker_observation": missing_observation, "altered_gain": inaccurate_grade,
            "resumed_from_update": probe.WARMUP, "replayed_updates": probe.HORIZON, "critic_width": width,
            "impulse": arm, "peak_horizon": int(h), "stratum": ("common", "rare")[stratum],
            "reproduced_context_sha256": resumed, "raw_result_sha256": file_hash(directory / "raw-result.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt_directory", type=Path)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(replay(parser.parse_args().attempt_directory), indent=2))
