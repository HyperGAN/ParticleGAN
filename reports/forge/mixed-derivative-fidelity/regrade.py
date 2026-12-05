"""Replay the registered gate from its compact receipt or the original archived attempt."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch

from experiments.forge.contracts import file_hash
from experiments.forge.mixed_derivative import geometry, metrics
from experiments.forge.views import grade_result


def replay(receipt_path, task, attempt=None):
    receipt = json.loads(receipt_path.read_text())
    packet = receipt["grade_input"]
    if attempt is not None:
        for name, digest in receipt["archive_file_sha256"].items():
            if file_hash(attempt / name) != digest:
                raise ValueError(f"archive file mismatch: {name}")
        packet = json.loads((attempt / "raw-result.json").read_text())
    actual = grade_result(task, packet)
    if actual != receipt["corrected_grade"]:
        raise ValueError("replayed grade differs from the correction receipt")

    if attempt is not None:
        torch.set_num_threads(1)
        archive = torch.load(attempt / "gradient-vectors.pt", map_location="cpu", weights_only=True)
        for name, gain in (("unaltered", 1), ("reversed", -1), ("hundredfold", 100), ("detached", 0)):
            changed = deepcopy(packet)
            evidence = changed["evidence"]
            for row, obs, vectors in zip(evidence["comparisons"], evidence["observations"], archive, strict=True):
                if vectors["step"] != row["step"] or vectors["exact"].numel() != receipt["parameter_count"]:
                    raise ValueError("incompatible gradient archive")
                row["terms"] = geometry(gain * vectors["measured"], vectors["exact"], vectors["independent"])
                obs.update(metrics(row["terms"]))
            evidence["live"] = evidence["observations"][-1]
            verdict = grade_result(task, changed)
            control = {"gate_status": verdict["status"], "failed_bounds": verdict["evaluator_result"]["failed_bounds"],
                       "final": evidence["live"]}
            if control != receipt["full_vector_replay_controls"][name]:
                raise ValueError(f"gradient replay differs for control {name}")
    return {"original": receipt["original_grade"]["status"], "corrected": actual["status"], "terminal": actual["metrics"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, help="Verify the original bulk files and replay the damaged vectors too.")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    task_path = here.parents[2] / "configs/forge/tasks/mixed_derivative_r1r2.json"
    print(json.dumps(replay(here / "receipt.json", json.loads(task_path.read_text()), args.attempt), indent=2))
