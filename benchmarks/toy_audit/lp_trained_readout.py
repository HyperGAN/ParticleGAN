"""Capture the five scored LP panels in the public API run and replay the frozen readout."""
from __future__ import annotations

import argparse
import json
from functools import wraps
from pathlib import Path

import numpy as np
import torch

from . import api_contract, api_run
from .api_global_minima import score_global_minima_lp_polytope
from .lp_error_localization import score_pairs

CASE = "api-global-minima-lp-polytope"
RECIPE = "unified_v18"
TASK = api_contract.ROOT / "configs/forge/tasks/global_minima_lp_polytope.json"
STEPS = (2500, 2625, 2750, 2875, 3000)
PREREQUISITES = {"finite_fraction", "cost_norm_rms_err", "cost_angle_ks",
                 "lp_feas_violation_mean", "lp_feas_violation_p95"}


def capture(fixture, output: Path) -> None:
    """Record the return value of this instance's public sampler, before the scorer sees it."""
    sample = fixture.trainer.sample

    @wraps(sample)
    def record(n, **kwargs):
        draws = sample(n, **kwargs)
        step = fixture.completed_steps
        if step in STEPS:
            if (n != 4096 or draws.shape != (4096, 4) or kwargs.get("ema", False)
                    or kwargs.get("output_noise") is not False or kwargs.get("generator") is None):
                raise ValueError(f"unexpected live sampling contract at {step}")
            with (output / f"joint-{step}.npy").open("xb") as f:
                np.save(f, draws.detach().cpu().numpy(), allow_pickle=False)
        return draws

    fixture.trainer.sample = record


def replay(output: Path) -> dict:
    receipt = json.loads((output / "receipt.json").read_text())
    if (receipt["status"] != "COMPLETE" or not receipt["default_protocol_complete"]
            or not receipt["source_unchanged"] or receipt["case"]["id"] != CASE
            or receipt["recipe"]["name"] != RECIPE or receipt["seed"] != 0
            or receipt["completed_updates"] != 3000 or receipt["protocol"]["evaluation_samples"] != 4096
            or receipt["protocol"]["metric_evaluation_steps"][-5:] != list(STEPS)):
        raise ValueError("a complete source-bound run of the frozen LP case and recipe is required")
    rows = []
    observations = {r["step"]: r for r in receipt["observations"]}
    for step in STEPS:
        path = output / f"joint-{step}.npy"
        pairs = np.load(path, allow_pickle=False)
        if pairs.shape != (4096, 4):
            raise ValueError(f"missing joint draws at {step}")
        scored = score_global_minima_lp_polytope(torch.from_numpy(pairs))
        if scored["metrics"] != observations[step]["metrics"]:
            raise ValueError(f"retained panel differs from canonical observation at {step}")
        diag = score_pairs(pairs)
        failed = [bound for bound in scored["failed_bounds"] if bound.split()[0] in PREREQUISITES]
        comparison = [diag["bands"][band] for band in ("angular_only", "regret_only")]
        if any(band["rows"] < 10 for band in comparison):
            failed.append("fewer than ten rows in a disagreement band")
        misses = sum(band["rows"] - band["paired_hit"] for band in comparison)
        runner_up = sum(band["wrong_runner_up"] for band in comparison)
        if misses > 2 * runner_up:
            failed.append("majority of disagreement-band misses outside runner-up category")
        rows.append({"step": step, "panel_sha256": api_run.file_hash(path), "metrics": scored["metrics"],
                     "failed_task_bounds": scored["failed_bounds"], "failed_readout_requirements": failed,
                     **diag})
    differences = [r["angular_minus_regret_only_rate"] for r in rows]
    interpretation = "UNRESOLVED"
    if all(not r["failed_readout_requirements"] for r in rows):
        if all(d >= 0.20 for d in differences):
            interpretation = "angular_window"
        elif all(d <= -0.20 for d in differences):
            interpretation = "objective_tolerance"
    return {"case": CASE, "recipe_name": RECIPE, "seed": receipt["seed"], "source": receipt["source"]["commit"],
            "runtime": receipt["runtime"], "resolved_recipe": receipt["recipe"],
            "reproducibility": receipt["reproducibility"], "canonical_task_verdict": receipt["verdict"],
            "receipt_sha256": api_run.file_hash(output / "receipt.json"), "gif": receipt["artifacts"]["goal.gif"],
            "terminal": rows, "interpretation": interpretation}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="local artifact directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--replay", action="store_true", help="only score complete retained panels")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.replay:
        case = api_contract.discover()[CASE]
        task = json.loads(TASK.read_text())
        receipt = api_run.run_case(
            case, args.output, device=args.device, recipe_name=RECIPE, seed=0,
            wall_cap_seconds=task["resources"]["timeout_seconds"],
            audit_fixture=lambda fixture: capture(fixture, args.output),
        )
        if receipt["status"] != "COMPLETE":
            raise RuntimeError(f"{receipt['status']}: {receipt['failed_bounds']}")
    result = replay(args.output)
    api_run.write_json(args.output / "lp-readout.json", result)
    print(json.dumps({"task_verdict": result["canonical_task_verdict"], "interpretation": result["interpretation"]}))


if __name__ == "__main__":
    main()
