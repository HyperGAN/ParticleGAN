"""Observe the full parameter derivative of the R1/R2 scalar actually added to GANTrainer's loss."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import math
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .api import task_formulation_context
from .contracts import file_hash
from .sampling import TRAINING_UPDATE_MEASUREMENT
from .state import state_digest

TASK = "mixed_derivative_r1r2"
STEPS = 32
OBSERVATIONS = 6
TERMINAL = 3
RESOURCES = {"num_particles": 64, "z_dim": 8, "batch_size": 8}
PRIOR = {"kind": "mog", "sigma": 0.05, "standardize": False}
HOST = {
    "resources": RESOURCES, "target": "uniform sprites32; Gaussian jitter 0.02 clipped to [0,1]",
    "model": "CompactSpriteGenerator(8,32,3) and SmoothResNetGroupNormViTCritic(3,16,32,4)",
    "arithmetic": "FP32 model, math SDPA; FP64 independent reference on identical weights and actual training pair",
    "measured_object": "full parameter gradient of the public R1/R2 scalar returned inside the critic update",
}
THRESHOLDS = [
    ["gradient_cosine", ">=", 0.999], ["gradient_norm_ratio", ">=", 0.99],
    ["gradient_norm_ratio", "<=", 1.01], ["relative_gradient_error", "<=", 0.005],
]
SOURCES = ("experiments/forge/mixed_derivative.py", "benchmarks/toy_audit/api_aligned_laws_123.py",
           "benchmarks/toy_audit/api_four_laws_123.py", "particlegan/k3p.py",
           "particlegan/grad_regularizers.py", "particlegan/recipe_schedules.py", "particlegan/training.py")
REFERENCE_TOLERANCE = 1e-4
GUARDS = {"finite_state": True, "optimizer_roles": ["generator", "discriminator", "prior"],
          "exact_optimizer_updates": True, "mechanism_exercised": True, "rng_isolation": True}


def validate_task(task, root=None):
    e, v = task["execution"], task["evaluation"]
    if (task["id"] != TASK or task["adapter"] != "mixed_derivative" or e["host"] != TASK
            or e["host_definition"] != HOST or e["resources"] != RESOURCES or e["prior"] != PRIOR
            or e["steps"] != STEPS or e["execution_path"] != "public_trainer"
            or e["initializer"] != "deterministic_orthogonal" or e["prior_contract"] != "recipe_owned_v1"
            or v["kind"] != TASK or v["thresholds"] != THRESHOLDS or v["guards"] != GUARDS
            or v["eval_samples"] != RESOURCES["batch_size"] or v["observations"] != OBSERVATIONS
            or v["minimum_stable_checks"] != TERMINAL or v["sampling_law"] != TRAINING_UPDATE_MEASUREMENT
            or v["scoring_weights"] != "live" or v["eval_output_noise"] != "not_applied_to_measurement"
            or set(v["sources"]) != set(SOURCES)):
        raise ValueError("mixed-derivative host, measured update, bounds or reference contract differs")
    if root is not None:
        for path in SOURCES:
            if file_hash(Path(root) / path) != v["sources"][path]:
                raise ValueError(f"mixed-derivative source differs: {path}")


def check_recipe(recipe):
    if (recipe.effective_critic_formulation not in ("k3p", "bcap") or recipe.reg_arm != "a_r1r2"
            or recipe.reg_every != 1 or recipe.reg_coeff <= 0 or recipe.reg_coeff_end == 0
            or recipe.reg_real_weight + recipe.reg_fake_weight <= 0 or recipe.input_noise_std != 0
            or recipe.serve_average):
        raise ValueError("requires an active every-update public squared-L2 R1/R2 objective, clean critic input and live weights")


def preflight(task, candidate, root=None):
    try:
        validate_task(task, root)
        check_recipe(task_formulation_context(candidate, task, {"seed": 0}, root=root).recipe)
    except (ValueError, TypeError, OSError, KeyError) as error:
        return [str(error)]
    return []


def build_run(request, task, output, device):
    from benchmarks.toy_audit.api_aligned_laws_123 import CompactSpriteGenerator, SmoothResNetGroupNormViTCritic
    from .adapters import _Run
    ctx = task_formulation_context(request["candidate"], task, request["protocol"], device=device)
    check_recipe(ctx.recipe)
    g = ctx.construct(lambda: CompactSpriteGenerator(z_dim=8, base_ch=32, out_ch=3), component="generator")
    d = ctx.construct(lambda: SmoothResNetGroupNormViTCritic(in_ch=3, base_ch=16, vit_dim=32, vit_heads=4),
                      component="discriminator")
    trainer = ctx.build_trainer(g.to(device), d.to(device), max_steps=STEPS)
    return _Run(ctx, trainer, output, task, sampling_law=TRAINING_UPDATE_MEASUREMENT,
                eval_output_noise="not_applied_to_measurement")


def gradient_vector(scalar, parameters, *, retain_graph=False):
    gradients = (torch.autograd.grad(scalar, parameters, retain_graph=retain_graph, allow_unused=True)
                 if scalar.requires_grad else [None] * len(parameters))
    return torch.cat([(torch.zeros_like(p) if g is None else g.detach()).flatten()
                      for p, g in zip(parameters, gradients)]).double()


def reference(critic, real, fake, coeff, weights):
    """Exact FP64 RoR plus an independent central input difference of first parameter derivatives."""
    model = deepcopy(critic).double()
    params = tuple(model.parameters())
    loss = real.new_zeros((), dtype=torch.float64)
    finite_difference = torch.zeros(sum(p.numel() for p in params), dtype=torch.float64, device=real.device)
    for inputs, weight in zip((real, fake), weights):
        x = inputs.detach().double().requires_grad_(True)
        grad_x, = torch.autograd.grad(model(x).sum(), x, create_graph=True)
        loss = loss + 0.5 * coeff * weight * grad_x.flatten(1).square().sum(1).mean()
        # Direction per row is grad_x D. Rescale the common perturbation so its largest L2 length is 1e-4.
        direction = grad_x.detach()
        h = 1e-4 / max(float(direction.flatten(1).norm(dim=1).max()), 1e-12)
        plus = model(x.detach() + h * direction).mean()
        minus = model(x.detach() - h * direction).mean()
        finite_difference += coeff * weight * gradient_vector(plus - minus, params) / (2 * h)
    return gradient_vector(loss, params), finite_difference


def geometry(measured, exact, independent):
    return {
        "measured_norm": float(measured.norm()), "reference_norm": float(exact.norm()),
        "inner_product": float(torch.dot(measured, exact)), "difference_norm": float((measured - exact).norm()),
        "reference_check_norm": float((exact - independent).norm()),
    }


def metrics(terms):
    n, m = terms["reference_norm"], terms["measured_norm"]
    if any(not math.isfinite(x) for x in terms.values()) or n <= 1e-10 or m < 0:
        raise ValueError("nonfinite or degenerate mixed-derivative reference")
    dot, diff = terms["inner_product"], terms["difference_norm"]
    tol = 1e-12 * max(n * n + m * m, 1e-20)
    if (diff < 0 or terms["reference_check_norm"] < 0 or abs(dot) > m * n + tol
            or abs(diff * diff - (n * n + m * m - 2 * dot)) > tol):
        raise ValueError("inconsistent full gradient geometry")
    return {"gradient_cosine": max(-1., min(1., terms["inner_product"] / (m * n))) if m else 0.,
            "gradient_norm_ratio": m / n, "relative_gradient_error": terms["difference_norm"] / n,
            "reference_relative_error": terms["reference_check_norm"] / n}


def failures(values):
    return [key for key, op, bound in THRESHOLDS
            if not (values[key] >= bound if op == ">=" else values[key] <= bound)]


class PenaltyObservation:
    """Pass through the exact live loss and read its gradient before the optimizer consumes the graph."""

    def __init__(self, run):
        self.run = run
        self.trainer = run.trainer
        self.actual = self.trainer.penalty
        self.observation = None

    def __getattr__(self, key):
        return getattr(self.actual, key)

    @property
    def collect_stats(self):
        return self.actual.collect_stats

    @collect_stats.setter
    def collect_stats(self, value):
        self.actual.collect_stats = value

    def __call__(self, critic, real, fake):
        if self.observation is not None or critic.critic is not self.trainer.D or critic.std != 0 or (critic.bf16 and real.is_cuda):
            raise ValueError("expected exactly one live FP32 noiseless critic-penalty application")
        loss = self.actual(critic, real, fake)
        self.observation = self.run.evaluate(lambda: self._measure(real, fake, loss))
        return loss

    def _measure(self, real, fake, loss):
        measured = gradient_vector(loss, tuple(self.trainer.D.parameters()), retain_graph=True)
        rec = self.trainer.recipe
        completed = self.trainer.completed_steps
        from particlegan.recipe_schedules import cosine_value
        coeff = (rec.reg_coeff if rec.reg_coeff_end is None else
                 cosine_value(completed, rec.reg_coeff, rec.reg_coeff_end, rec.reg_coeff_anneal_end, rec.total_steps))
        exact, check = reference(self.trainer.D, real, fake, coeff, (rec.reg_real_weight, rec.reg_fake_weight))
        return {"terms": geometry(measured, exact, check), "coeff": coeff,
                            "observed_coeff": self.actual.regularizer.coeff,
                            "weights": [rec.reg_real_weight, rec.reg_fake_weight],
                            "real_sha256": state_digest(real.detach()), "fake_sha256": state_digest(fake.detach()),
                            "critic_sha256": state_digest(self.trainer.D.state_dict()),
                            "actual_type": type(self.actual).__module__ + "." + type(self.actual).__qualname__,
                            "vectors": (measured.cpu(), exact.cpu(), check.cpu())}


@contextmanager
def observe_penalty(run):
    trainer = run.trainer
    observer = PenaltyObservation(run)
    trainer.penalty = observer
    try:
        yield observer
    finally:
        trainer.penalty = observer.actual


def run(request, task, output, device):
    from benchmarks.toy_audit.api_aligned_laws_123 import sample_sprites_target
    from .adapters import _checkpoints, _event, _save_observer_outputs
    from .capability_probe_adapter import _render_training_gif

    validate_task(task)
    if request["protocol"]["seed"] != 0:
        raise ValueError("protocol seed 0 required")
    run = build_run(request, task, output, device)
    ctx = run.context
    rng = ctx.streams.generator("data", component="target", purpose="training", device="cpu")
    batch_hash = hashlib.sha256()
    checkpoints = set(_checkpoints(task))
    observations, comparisons, frames, vectors = [], [], [], []
    with sdpa_kernel(SDPBackend.MATH):
        for step in range(1, STEPS + 1):
            batch = sample_sprites_target(ctx.recipe.batch_size, rng)
            batch_hash.update(batch.numpy().tobytes())
            if step not in checkpoints:
                run.step(batch.to(device))
                continue
            with observe_penalty(run) as tap:
                run.step(batch.to(device))
            if tap.observation is None:
                raise ValueError("the measured public penalty was never called")
            comparison = tap.observation
            measured, exact, independent = comparison.pop("vectors")
            vectors.append({"step": step, "measured": measured, "exact": exact, "independent": independent})
            comparisons.append({"step": step, **comparison})
            values = metrics(comparison["terms"])
            observations.append({"step": step, **values})
            failed = failures(values)
            # One common set of indices in parameter enumeration order for media only; all entries determine the gates.
            idx = torch.linspace(0, len(exact) - 1, 256).long()
            extent = max(float(measured[idx].abs().max()), float(exact[idx].abs().max()), 1e-12) * 1.1
            frame = {"step": step, "passed": not failed, "failed_bounds": failed, "metrics": values,
                     "views": [{"kind": "scatter", "title": "R1/R2 parameter derivatives at the measured update",
                                "xlabel": "exact FP64 derivative", "ylabel": "observed FP32 derivative",
                                "aspect": "equal", "xlim": [-extent, extent], "ylim": [-extent, extent],
                                "target": torch.stack((exact[idx], exact[idx]), 1),
                                "samples": torch.stack((exact[idx], measured[idx]), 1),
                                "caption": "Diagonal is the exact reference. 256 displayed entries; full vectors are scored."}]}
            frames.append(frame)
            _event("observation", task=TASK, step=step, metrics=values, failed_bounds=failed)
    archive = _save_observer_outputs(output, "gradient-vectors.pt", vectors, kind="full_penalty_gradients")
    frames_file = _save_observer_outputs(output, "scored-frames.pt", frames, kind="actual_derivative_observations")
    return run.receipt({"observations": observations, "live": observations[-1], "comparisons": comparisons,
                        "batch_sequence_sha256": batch_hash.hexdigest(), "gradient_archive": archive,
                        "scored_frames": frames_file, "actual_training_gif": _render_training_gif(task, frames, output),
                        "scoring_weights": "live", "executed_scoring_weights": "live"}, save_state=False)


def grade(task, evidence, recipe):
    """Validate sufficient statistics against the frozen schedule before Forge grades terminal bounds."""
    from .adapters import _checkpoints
    from .views import _digest
    from particlegan.recipe_schedules import cosine_value
    validate_task(task)
    steps = _checkpoints(task)
    observations, comparisons = evidence["observations"], evidence["comparisons"]
    if ([row["step"] for row in observations] != steps or [row["step"] for row in comparisons] != steps
            or evidence["live"] != observations[-1]):
        return "INCOMPLETE", "complete mixed-derivative comparison schedule required"
    if (evidence.get("executed_scoring_weights") != "live" or recipe.get("reg_arm") != "a_r1r2"
            or recipe.get("reg_every") != 1 or recipe.get("input_noise_std") != 0
            or recipe.get("total_steps") != STEPS or recipe.get("serve_average") != 0):
        return "INVALID", "recorded recipe or served object differs from the measured R1/R2 objective"
    if len(evidence["rng_audits"]) != len(steps):
        return "INCOMPLETE", "missing per-observation RNG audits"
    if any(a["changed_streams"] or a["unintended_rng_deviations"] for a in evidence["rng_audits"]):
        return "INVALID", "gradient observer consumed random numbers"
    for obs, pair in zip(observations, comparisons):
        if not all(_digest(pair[k]) for k in ("real_sha256", "fake_sha256", "critic_sha256")):
            return "INCOMPLETE", "missing actual training panel or critic identity"
        if pair["actual_type"] != "particlegan.k3p.CriticPenalty":
            return "INVALID", "wrong measured public penalty implementation"
        coeff = recipe["reg_coeff"]
        if recipe.get("reg_coeff_end") is not None:
            coeff = cosine_value(pair["step"] - 1, coeff, recipe["reg_coeff_end"],
                                 recipe.get("reg_coeff_anneal_end", 0.2), recipe["total_steps"])
        if pair["weights"] != [recipe["reg_real_weight"], recipe["reg_fake_weight"]]:
            return "INVALID", "reference weights differ from the resolved real/fake recipe weights"
        if pair["coeff"] != coeff or pair["observed_coeff"] != coeff:
            return "INVALID", "penalty coefficient does not match actual recipe clock"
        expected = metrics(pair["terms"])
        if obs != {"step": pair["step"], **expected} or expected["reference_relative_error"] > REFERENCE_TOLERANCE:
            return "INVALID", "gradient metrics or independent reference disagree"
    for field, count in (("actual_training_gif", "frames"), ("gradient_archive", "observation_count"),
                         ("scored_frames", "observation_count")):
        if not _digest(evidence[field]["sha256"]) or evidence[field][count] != len(steps):
            return "INCOMPLETE", "missing measured gradient archive or training media"
    checkpoint = evidence["provenance_checkpoint"]
    if (checkpoint["completed_steps"] != STEPS or not _digest(checkpoint["state_sha256"])
            or not _digest(checkpoint["sha256"]) or not _digest(evidence["batch_sequence_sha256"])):
        return "INCOMPLETE", "missing final checkpoint or training batch identity"
    return None
