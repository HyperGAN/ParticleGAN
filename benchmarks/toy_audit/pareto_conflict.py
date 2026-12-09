"""Two softplus losses on an actual public generator optimizer. CPU component diagnostic."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import subprocess
import time

import torch
from torch import nn
from torch.nn import functional as F

from experiments.forge.contracts import atomic_json, file_hash
from experiments.forge.state import state_digest
from particlegan import init
from experiments.forge.api import resolve_public_recipe
from particlegan.optim.constraint_geometry import constraint_geometry_backward

ROOT = Path(__file__).resolve().parents[2]
CANDIDATE = "configs/forge/ideas/bispf-optimized-v1.json"
PROTOCOL = "reports/forge/pareto-conflict/protocol.md"
ARMS = {"scale_1_4": (-0.98, (1., 4.)), "scale_4_1": (-0.98, (4., 1.)),
        "exact_opposition": (-1., (1., 4.))}
STEPS = 8
MARGIN_GATE = 0.5
PROGRESS_GATE = 1e-4


def features(cosine):
    return torch.tensor([[1., 0.], [cosine, math.sqrt(1. - cosine * cosine)]])


def loss_values(model, inputs, scales):
    return F.softplus(model(inputs).flatten()) * scales


def measure(model, inputs, scales):
    losses = loss_values(model, inputs, scales)
    normals = torch.stack([torch.autograd.grad(loss, model.weight, retain_graph=True)[0].flatten()
                           for loss in losses]).detach().double()
    return losses, normals


def score_step(before, after, normals, loss_before, loss_after):
    """Evaluate measured losses and displacement, including the finite-step size."""
    delta = (after.double() - before.double()).flatten()
    lengths = normals.norm(dim=1)
    values = (delta, lengths, normals, loss_before, loss_after)
    if any(not torch.isfinite(value).all() for value in values) or (lengths <= 0).any():
        raise ValueError("two nonzero, finite measured gradients and finite objective values required")
    unit = normals / lengths[:, None]
    # The norm of half the sum equals sqrt((1 + cosine)/2), including opposition.
    attainable_margin = float(unit.mean(dim=0).norm())
    step_length = float(delta.norm())
    progress = ((loss_before.double() - loss_after.double()) / lengths).tolist()
    if attainable_margin < 1e-12:
        status, fraction = "INELIGIBLE", None
    else:
        fraction = float((-unit @ delta).min()) / (attainable_margin * step_length) if step_length else 0.
        status = "PASS" if fraction >= MARGIN_GATE and min(progress) >= PROGRESS_GATE else "FAIL"
    return {"gradient_cosine": float(unit[0] @ unit[1]), "attainable_unit_margin": attainable_margin,
            "step_length": step_length, "fraction_of_attainable_margin": fraction,
            "finite_decrease_per_gradient_norm": progress, "status": status}


def initialize():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = nn.Linear(2, 1, bias=False, dtype=torch.float32, device="cpu")
        init.deterministic_orthogonal_(model, seed=0)
        constructor_rng = torch.get_rng_state().clone()
    return model, constructor_rng


def controls():
    inputs, scales = features(-0.98).double(), torch.tensor([1., 4.], dtype=torch.float64)
    base = torch.tensor([.2, -.4], dtype=torch.float64)
    descent = -inputs.sum(dim=0)
    bisector = descent / descent.norm()
    normals = (scales * torch.sigmoid(inputs @ base))[:, None] * inputs
    def losses(weight):
        return scales * F.softplus(inputs @ weight)
    # Difference individual losses along each coordinate to check the analytic normals.
    eps = 1e-5
    numeric = torch.stack([(losses(base + eps * e) - losses(base - eps * e)) / (2 * eps)
                           for e in torch.eye(2, dtype=torch.float64)], dim=1)
    torch.testing.assert_close(normals, numeric, atol=1e-9, rtol=1e-8)
    scores = {}
    for label, delta in {"bisector": .01 * bisector, "one_objective": -.01 * inputs[0],
                         "zero": torch.zeros_like(base), "tiny_bisector": 1e-7 * bisector}.items():
        scores[label] = score_step(base, base + delta, normals, losses(base), losses(base + delta))
    if {key: value["status"] for key, value in scores.items()} != {
        "bisector": "PASS", "one_objective": "FAIL", "zero": "FAIL", "tiny_bisector": "FAIL"
    }:
        raise RuntimeError("scorer controls did not distinguish opposing, vanishing and feasible moves")
    return scores


def execute_arm(name, recipe, output, deadline):
    cosine, scales = ARMS[name]
    inputs, scales = features(cosine), torch.tensor(scales)
    model, constructor_rng = initialize()
    initial_digest = state_digest(model.state_dict())
    optimizer = recipe.make_generator_optimizer(model)
    steps = []
    for step in range(1, STEPS + 1):
        if time.monotonic() > deadline:
            raise TimeoutError("component diagnostic exceeded its 60-second compute reservation")
        optimizer.zero_grad(set_to_none=True)
        before = model.weight.detach().clone()
        losses, normals = measure(model, inputs, scales)
        constraint_geometry_backward(losses.sum(), optimizer, tuple(losses),
                                     protected_evaluator=lambda: tuple(loss_values(model, inputs, scales)))
        optimizer.step()
        with torch.no_grad():
            after = loss_values(model, inputs, scales)
            row = score_step(before, model.weight, normals, losses.detach(), after)
        if not math.isclose(row["gradient_cosine"], cosine, abs_tol=1e-6):
            raise RuntimeError("observed conflict geometry differs from frozen input directions")
        if (row["status"] == "INELIGIBLE") != (cosine == -1.):
            raise RuntimeError("observed common-descent eligibility differs from frozen geometry")
        row.update(step=step, weight_before=before.flatten().tolist(), weight_after=model.weight.detach().flatten().tolist(),
                   losses_before=losses.detach().tolist(), losses_after=after.tolist())
        print(json.dumps({"arm": name, **row}, allow_nan=False), flush=True)
        steps.append(row)
    count = int(optimizer.state[model.weight]["step"])
    if count != STEPS:
        raise RuntimeError("public optimizer counter differs from update budget")
    state = {"steps": count, "arm": name, "model": model.state_dict(),
             "optimizer": optimizer.state_dict(), "recipe": recipe.to_dict(), "constructor_rng": constructor_rng}
    from experiments.forge.adapters import _finite_tree
    if not _finite_tree(state["model"]) or not _finite_tree(state["optimizer"]):
        raise FloatingPointError("public optimizer or model state became nonfinite")
    checkpoint = output / (name + ".pt")
    torch.save(state, checkpoint)
    return steps, {"initial_weight_state_sha256": initial_digest, "final_state_sha256": state_digest(state),
                   "checkpoint_file_sha256": file_hash(checkpoint),
                   "optimizer_class": type(optimizer).__name__, "optimizer_updates": count}


def render(rows, output, status):
    from benchmarks.toy_audit.api_run import render_gif

    frames = []
    for index in range(STEPS):
        pair = [rows[name][index] for name in ("scale_1_4", "scale_4_1")]
        views = []
        for name, gate, values in (
            ("Fraction of attainable directional margin", MARGIN_GATE,
             [row["fraction_of_attainable_margin"] for row in pair]),
            ("Smaller normalized finite decrease", PROGRESS_GATE,
             [min(row["finite_decrease_per_gradient_norm"]) for row in pair]),
        ):
            views.append({"kind": "bar", "title": name, "target": [gate, gate], "samples": values,
                          "caption": "Left arm scales (1,4). Right arm scales (4,1). Gray shows the lower bound."})
        frames.append({"step": index + 1, "views": views, "passed": all(r["status"] == "PASS" for r in pair),
                       "failed_bounds": [name for name, arm in zip(("scale_1_4", "scale_4_1"), pair)
                                         if arm["status"] != "PASS"], "metrics": {}})
    render_gif({"id": "pareto-conflict", "goal": "Does each actual update lower both protected losses?",
                "default_steps": STEPS}, frames, output / "goal.gif", full_budget=True,
               requested_steps=STEPS, final_verdict=status)


def arm_summary(name, points):
    """Summarize the validated observations while preserving the ineligible arm."""
    eligible = name != "exact_opposition"
    passing_steps = sum(point["status"] == "PASS" for point in points)
    return {"status": ("PASS" if passing_steps == len(points) else "FAIL") if eligible else "INELIGIBLE",
            "passing_steps": passing_steps if eligible else None,
            "min_fraction_of_attainable_margin": min(point["fraction_of_attainable_margin"]
                                                      for point in points) if eligible else None,
            "min_finite_decrease_per_gradient_norm": min(min(point["finite_decrease_per_gradient_norm"])
                                                          for point in points),
            "max_step_length": max(point["step_length"] for point in points),
            "first_losses": points[0]["losses_before"], "last_losses": points[-1]["losses_after"]}


def experiment(recipe, output):
    output.mkdir(exist_ok=True, parents=True)
    observed_controls = controls()
    start = time.monotonic()
    rows, arms = {}, {}
    ambient = torch.get_rng_state().clone()
    for arm in ARMS:
        rows[arm], info = execute_arm(arm, recipe, output, start + 60.)
        arms[arm] = {**info, **arm_summary(arm, rows[arm])}
    if len({arm["initial_weight_state_sha256"] for arm in arms.values()}) != 1:
        raise RuntimeError("matched arm initializations differ")
    if not torch.equal(ambient, torch.get_rng_state()):
        raise RuntimeError("component observations or updates consumed ambient randomness")
    if time.monotonic() - start > 60:
        raise TimeoutError("component diagnostic exceeded its 60-second compute reservation")
    elapsed = time.monotonic() - start
    status = "PASS" if all(arms[key]["status"] == "PASS" for key in ("scale_1_4", "scale_4_1")) else "FAIL"
    render(rows, output, status)
    return rows, arms, status, elapsed, observed_controls


def run(output):
    card = json.loads((ROOT / CANDIDATE).read_text())
    recipe = resolve_public_recipe(card)
    _, arms, status, elapsed, observed_controls = experiment(recipe, output)
    receipt = {"source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "source_files": {p: file_hash(ROOT / p) for p in
                                (CANDIDATE, PROTOCOL, str(Path(__file__).resolve().relative_to(ROOT)))},
               "stage": "generator_optimizer_component", "candidate": card["id"],
               "resolved_recipe_sha256": state_digest(recipe.to_dict()), "global_trainer_qualification": False,
               "seed": 0, "device": "cpu", "python": platform.python_version(), "torch": str(torch.__version__),
               "cpu_threads": torch.get_num_threads(), "elapsed_seconds": elapsed, "status": status, "arms": arms,
               "analytic_controls": observed_controls, "gif_sha256": file_hash(output / "goal.gif")}
    atomic_json(output / "receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args().output)
