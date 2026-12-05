"""Measure protected-loss conflict on the live decoder of the public four-mode AE-GAN."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments.forge.contracts import atomic_json, file_hash
from experiments.forge.state import state_digest
from . import api_contract, api_model_ae, api_run

CASE_ID = "api-model-ae-gan-multimodal"
UPDATES = 1200


@dataclass(frozen=True)
class Direction:
    cosine: float | None
    displacement: float
    opportunity: str
    joint_fraction: float | None


def score_direction(first, second, delta) -> Direction:
    """First-order decreases on this block, normalized by the best common direction."""
    first, second, delta = (v.detach().flatten().double() for v in (first, second, delta))
    if not (first.shape == second.shape == delta.shape and first.numel()):
        raise ValueError("two equal nonempty gradients and their applied displacement required")
    if not all(torch.isfinite(v).all() for v in (first, second, delta)):
        raise ValueError("nonfinite objective gradient or displacement")
    norms = first.norm(), second.norm()
    distance = float(delta.norm())
    if min(norms) == 0:
        return Direction(None, distance, "zero_gradient", None)
    u, v = first / norms[0], second / norms[1]
    cosine = float(torch.dot(u, v).clamp(-1, 1))
    if cosine <= -1 + 1e-10:
        return Direction(cosine, distance, "exact_opposition", None)
    opportunity = "near_opposition" if cosine <= -0.9 else "outside_band"
    optimum = math.sqrt((1 + cosine) / 2)
    fraction = None if distance == 0 else min(float(-u @ delta), float(-v @ delta)) / (distance * optimum)
    return Direction(cosine, distance, opportunity, fraction)


def summarize(rows):
    if [r["step"] for r in rows] != list(range(1, UPDATES + 1)):
        raise ValueError("complete ordered decoder observations are required")
    near = [r for r in rows if r["opportunity"] == "near_opposition"]
    quarters = [sum((r["step"] - 1) // 300 == q for r in near) for q in range(4)]
    enough = len(near) >= 10 and sum(n > 0 for n in quarters) >= 3
    progress = sum(r["displacement"] > 1e-8 and r["joint_fraction"] >= 0.10 for r in near)
    rate = progress / len(near) if near else None
    cosines = [r["cosine"] for r in rows if r["cosine"] is not None]
    return {
        "outcome": ("PASS" if rate >= 0.90 else "FAIL") if enough else "INSUFFICIENT_EXPOSURE",
        "updates": len(rows), "near_opposition": len(near), "near_by_quarter": quarters,
        "zero_gradient": sum(r["opportunity"] == "zero_gradient" for r in rows),
        "exact_opposition": sum(r["opportunity"] == "exact_opposition" for r in rows),
        "negative_cosine_steps": sum(c < 0 for c in cosines),
        "minimum_cosine": min(cosines, default=None), "median_cosine": float(np.median(cosines)) if cosines else None,
        "progress_on_near_steps": progress, "progress_fraction_on_near_steps": rate,
    }


def attach(fixture, stack, rows, trace):
    """Read the two existing objective graphs just before backward, then observe the step."""
    params = tuple(fixture.G.parameters())
    original = getattr(fixture.opt_g, "bind_protected_losses", None)
    pending = []

    def bind(losses, *, protected_evaluator=None):
        if pending or len(losses) != 2:
            raise ValueError("expected exactly one decoder measurement per two-loss generator update")
        before = torch.cat([p.detach().flatten() for p in params])
        grads = [torch.cat([g.flatten() for g in torch.autograd.grad(loss, params, retain_graph=True)])
                 for loss in losses]
        pending.append((before, *grads))
        if original is not None:
            original(losses, protected_evaluator=protected_evaluator)

    optimizer_step = fixture.opt_g.step

    def observe(*args, **kwargs):
        result = optimizer_step(*args, **kwargs)
        before, first, second = pending.pop()
        after = torch.cat([p.detach().flatten() for p in params])
        row = vars(score_direction(first, second, after - before)) | {"step": len(rows) + 1}
        rows.append(row)
        trace.write(json.dumps(row, allow_nan=False) + "\n")
        return result

    stack.enter_context(patch.object(fixture.opt_g, "bind_protected_losses", bind, create=True))
    stack.enter_context(patch.object(fixture.opt_g, "step", observe))


def render(rows, path):
    """One frame per quarter with identical limits and the frozen exposure threshold."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image

    frames = []
    for end in range(300, UPDATES + 1, 300):
        fig = Figure(figsize=(7, 3.6), dpi=100)
        canvas = FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.set(xlim=(0, UPDATES), ylim=(-1.05, 1.05), xlabel="Generator update",
               ylabel="Reconstruction / adversarial gradient cosine",
               title=f"Four-mode AE-GAN, shared decoder through update {end}")
        ax.axhspan(-1, -0.9, alpha=0.25, color="darkorange", label="Near-opposition band")
        ax.plot([r["step"] for r in rows[:end]], [r["cosine"] for r in rows[:end]], lw=0.7)
        ax.legend(loc="upper left")
        fig.tight_layout()
        canvas.draw()
        frames.append(Image.fromarray(np.asarray(canvas.buffer_rgba())[:, :, :3].copy()))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=800, loop=0)


def run(output: Path):
    case = api_contract.discover()[CASE_ID]
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    rows, receipts, checks = [], {}, {}
    for arm in ("observed", "replay"):
        torch.manual_seed(0)
        with ExitStack() as stack:
            hook = None
            if arm == "observed":
                trace = stack.enter_context((output / "updates.jsonl").open("w", buffering=1))
                def hook(fixture):
                    attach(fixture, stack, rows, trace)
            result = api_run.run_case(case, output / arm, recipe_name=api_model_ae.DEFAULT_RECIPE,
                                      seed=0, frames=9, wall_cap_seconds=600, audit_fixture=hook)
        if result["status"] != "COMPLETE" or not result["default_protocol_complete"]:
            raise RuntimeError(f"{arm} did not complete: {result['failed_bounds']}")
        checkpoint = torch.load(output / arm / "final-state.pt", map_location="cpu", weights_only=False)
        readings = [(r["step"], r["metrics"], r["passed"]) for r in result["observations"]]
        checks[arm] = dict(initial_state=result["reproducibility"]["initial_state_sha256"],
                           checkpoint=state_digest(checkpoint), scores=state_digest(readings),
                           batches=result["reproducibility"]["batch_sequence_sha256"],
                           recipe=state_digest(result["recipe"]))
        receipts[arm] = file_hash(output / arm / "receipt.json")
    if checks["observed"] != checks["replay"]:
        raise RuntimeError("instrumented and uninstrumented runs differ")
    render(rows, output / "conflict.gif")
    atomic_json(output / "summary.json", dict(
        case=CASE_ID, candidate=api_model_ae.DEFAULT_RECIPE, seed=0, runtime=result["runtime"],
        source_commit=result["source"]["commit"],
        observer_sha256=file_hash(Path(__file__)), qualification_input=False,
        protocol_sha256=file_hash(api_contract.ROOT / "reports/forge/ae-objective-conflict/protocol.md"),
        full_receipts_sha256=receipts, replay_digests=checks, sampling=case["sampling"],
        actual_training_gif_sha256=file_hash(output / "conflict.gif"),
        numerical_task_verdict=result["verdict"], terminal_task_metrics=result["observations"][-1]["metrics"],
        diagnostic=summarize(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
