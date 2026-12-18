#!/usr/bin/env python
"""Unified CLI runner & registry for PR #748 isolated ``unified_v20`` Law experiments (Exp 1–7)."""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.slider_laws.common import (  # noqa: E402
    OUTCOME_ERROR,
    PROTOCOL_SEED,
    SCHEMA_VERSION,
    format_leaderboard,
    log_line,
    write_json_receipt,
)

REGISTRY: dict[str, str] = {
    "1": "experiments.slider_laws.exp1_lockdown:run_experiment",
    "2": "experiments.slider_laws.exp2_ada:run_experiment",
    "3": "experiments.slider_laws.exp3_etc:run_experiment",
    "4": "experiments.slider_laws.exp4_bank_bipolar:run_experiment",
    "5": "experiments.slider_laws.exp5_secant_thermal:run_experiment",
    "6": "experiments.slider_laws.exp6_polar_lora:run_experiment",
    "7": "experiments.slider_laws.exp7_combined_slider:run_experiment",
}


def normalize_experiment_keys(raw: Sequence[str] | str | None) -> list[str]:
    """Parse ``--experiments 1,2,3`` or ``exp1 exp2`` into canonical sorted/ordered keys ``['1', ...]``."""
    if raw is None:
        return list(REGISTRY.keys())
    tokens: list[str] = []
    if isinstance(raw, str):
        tokens.extend(part.strip() for part in raw.split(",") if part.strip())
    else:
        for item in raw:
            tokens.extend(part.strip() for part in str(item).split(",") if part.strip())
    keys: list[str] = []
    for tok in tokens:
        norm = tok.lower().removeprefix("exp")
        if norm not in REGISTRY:
            raise ValueError(f"unknown experiment key {tok!r}; valid: {sorted(REGISTRY)}")
        if norm not in keys:
            keys.append(norm)
    if not keys:
        raise ValueError("no experiments selected")
    return keys


def load_runner(key: str) -> Callable[..., dict[str, Any]]:
    """Lazily import ``run_experiment`` callable for canonical key ``'1'..'7'``."""
    target = REGISTRY[key]
    mod_name, fn_name = target.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        help="Comma- or space-separated experiment numbers (e.g. 1,2,3 or exp1 exp4). Default: all 1..7.",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Target device ('cpu' or 'cuda' / 'cuda:0').")
    parser.add_argument("--seed", type=int, default=PROTOCOL_SEED, help="Protocol seed (default: 0).")
    parser.add_argument("--recipe", type=str, default="unified_v20", help="Recipe preset name (default: unified_v20).")
    parser.add_argument("--smoke", action="store_true", help="Run fast reduced-step smoke mode.")
    parser.add_argument(
        "--arms",
        nargs="+",
        default=None,
        help="Optional arm subset filter (comma- or space-separated) forwarded to single-experiment runs.",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory for per-experiment & summary JSON receipts.")
    args = parser.parse_args(argv)

    keys = normalize_experiment_keys(args.experiments)
    arm_filter: list[str] | None = None
    if args.arms:
        arm_filter = [p.strip() for item in args.arms for p in item.split(",") if p.strip()]

    t_all = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}
    had_error = False

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    for key in keys:
        exp_label = f"exp{key}"
        log_line(f"START {exp_label} device={args.device} recipe={args.recipe} smoke={args.smoke} seed={args.seed}")
        t0 = time.perf_counter()
        try:
            runner = load_runner(key)
            res = runner(
                device=args.device,
                seed=int(args.seed),
                smoke=bool(args.smoke),
                recipe_name=str(args.recipe),
                arms=arm_filter,
                out_dir=args.out_dir,
            )
            results[exp_label] = res
            v_status = res.get("verdict", {}).get("status", "UNKNOWN")
            if v_status == OUTCOME_ERROR:
                had_error = True
            log_line(
                f"END {exp_label} verdict={v_status} elapsed={time.perf_counter() - t0:.2f}s "
                f"summary={res.get('verdict', {}).get('summary', '')}"
            )
        except Exception as exc:
            had_error = True
            log_line(f"ERROR {exp_label}: {type(exc).__name__}: {exc}")
            results[exp_label] = {
                "schema_version": SCHEMA_VERSION,
                "experiment_id": exp_label,
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "verdict": {
                    "status": OUTCOME_ERROR,
                    "summary": f"{type(exc).__name__}: {exc}",
                    "primary_outcomes": {},
                    "control_outcomes": {},
                },
            }
        if args.out_dir is not None:
            write_json_receipt(args.out_dir / f"{exp_label}.json", results[exp_label])

    board_md = format_leaderboard(results)
    summary_payload = {
        "schema_version": SCHEMA_VERSION,
        "seed": int(args.seed),
        "device": str(args.device),
        "recipe": str(args.recipe),
        "smoke": bool(args.smoke),
        "experiments": keys,
        "elapsed_seconds": round(time.perf_counter() - t_all, 3),
        "results": results,
    }
    if args.out_dir is not None:
        write_json_receipt(args.out_dir / "summary.json", summary_payload)
        (args.out_dir / "leaderboard.md").write_text(board_md, encoding="utf-8")
    print("\n" + board_md, flush=True)
    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
