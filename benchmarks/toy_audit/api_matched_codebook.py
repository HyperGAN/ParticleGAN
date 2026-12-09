"""Paired training at two fixed observation-noise endpoints of the same hexagonal codebook."""
import hashlib
from copy import deepcopy

import torch

from experiments.forge.api import TRAINER_STREAM_BINDINGS
from experiments.forge.state import state_digest
from lib.toy_models import SimpleMLPDiscriminator, SimpleMLPGenerator

from .api_four_laws_123 import V2_SPECS, noisy_codebook_parameters

TASK_ID = "matched_hex_codebook_noise"
SOURCE_TASK = "fl_law1_noisy_atomic_codebook_v2"
BASE = V2_SPECS[SOURCE_TASK]
DELTA = 0.65
SPEC = {
    **{key: deepcopy(BASE[key]) for key in (
        "model", "prior", "resources", "steps", "eval_samples", "observations",
        "minimum_stable_checks", "sampling_law", "view_kind",
    )},
    "task_id": TASK_ID, "case_id": TASK_ID, "kind": TASK_ID, "law": "law1",
    "title": "Matched hexagonal codebook recovery at zero and positive jitter",
    "goal": "Recover the same atoms and Zipf masses at both observation-noise endpoints.",
    "target": "64 staggered hexagonal atoms, 8:1 Zipf masses, spacing 0.65, sigma/spacing 0 and 0.02.",
    "jitter_ratios": [0.0, 0.02], "spacing": DELTA,
}
SPECS = {TASK_ID: SPEC}
THRESHOLDS = {TASK_ID: [
    ["min_finite_fraction", "==", 1.0],
    ["shared_atom_recall", ">=", 0.96],
    ["max_mass_tv", "<=", 0.15],
    ["cross_endpoint_mass_tv", "<=", 0.10],
    ["max_rms_nearest_dist", "<=", 0.08],
    ["max_outlier_rate", "<=", 0.10],
]}


def _measure(samples, weights, centers):
    """Mass counts use the nearest cell; capture additionally requires near-center draws."""
    samples = samples.detach().to(device="cpu", dtype=torch.float32)
    if samples.ndim != 2 or samples.shape[1] != 2 or len(samples) < 16:
        raise ValueError("codebook observation requires at least 16 two-dimensional samples per arm")
    finite = torch.isfinite(samples).all(dim=1)
    # Use the full denominator even when some draws are invalid.
    distances, labels = torch.cdist(samples[finite], centers).min(dim=1)
    distances = distances / DELTA
    counts = torch.bincount(labels, minlength=len(weights))
    near = torch.bincount(labels[distances <= 0.25], minlength=len(weights))
    mass = counts.float() / len(samples)
    captured = near >= (0.25 * weights * len(samples)).clamp_min(2.0)
    return {
        "finite_fraction": float(finite.float().mean()), "atom_recall": float(captured.float().mean()),
        "mass_tv": float(0.5 * (mass - weights).abs().sum()),
        "rms_nearest_dist": float(distances.square().mean().sqrt()) if len(distances) else 1.,
        "outlier_rate": float(((distances > 0.20).sum() + (~finite).sum()) / len(samples)),
    }, {"captured": captured, "near_counts": near, "counts": counts, "mass": mass, "mass_error": mass - weights}


@torch.no_grad()
def score_pair(zero, jitter, references):
    weights, centers, _, _ = noisy_codebook_parameters()
    if zero.shape != jitter.shape:
        raise ValueError("paired codebook endpoints require equal sample counts and shapes")
    samples = {"zero": zero, "jitter": jitter}
    summaries, atoms = {}, {}
    for arm, draw in samples.items():
        summaries[arm], atoms[arm] = _measure(draw, weights, centers)
    shared = atoms["zero"]["captured"] & atoms["jitter"]["captured"]
    metrics = {
        "shared_atom_recall": float(shared.float().mean()),
        "max_mass_tv": max(x["mass_tv"] for x in summaries.values()),
        "cross_endpoint_mass_tv": float(0.5 * (atoms["zero"]["mass"] - atoms["jitter"]["mass"]).abs().sum()),
        "max_rms_nearest_dist": max(x["rms_nearest_dist"] for x in summaries.values()),
        "max_outlier_rate": max(x["outlier_rate"] for x in summaries.values()),
        "min_finite_fraction": min(x["finite_fraction"] for x in summaries.values()),
        **{f"{arm}_{name}": value for arm, result in summaries.items() for name, value in result.items()},
    }
    margins = {}
    failures = []
    for name, op, bound in THRESHOLDS[TASK_ID]:
        value = metrics[name]
        delta = (bound - value if op == "<=" else value - bound if op == ">=" else -abs(value - bound))
        margins[name] = delta / abs(bound)
        if delta < 0:
            failures.append(f"{name} {op} {bound}")
    views = [
        {"kind": "scatter", "title": title, "target": references[i][:512],
         "samples": samples[arm].detach().cpu()[:512], "xlim": [-3.2, 3.2], "ylim": [-3, 3],
         "aspect": "equal", "xlabel": "x", "ylabel": "y"}
        for i, (arm, title) in enumerate((("zero", "Exact atoms"), ("jitter", "Gaussian jitter (2% of spacing)")))
    ]
    result = {"metrics": metrics, "margins": margins, "min_margin": min(margins.values()),
              "passed": not failures, "failed_bounds": failures, "views": views}
    per_atom = {arm: {key: v.tolist() for key, v in data.items()} for arm, data in atoms.items()}
    return result, {"target_weights": weights.tolist(), "centers": centers.tolist(), **per_atom}


def paired_draw(n, rng):
    weights, centers, sigma, _ = noisy_codebook_parameters()
    labels = torch.multinomial(weights, n, replacement=True, generator=rng)
    eps = torch.randn((n, 2), generator=rng)
    exact = centers[labels]
    return exact, exact + sigma * eps, labels


def oracle_controls():
    weights, centers, _, ranks = noisy_codebook_parameters()
    exact, jitter, labels = paired_draw(4096, torch.Generator().manual_seed(1723))
    refs = [exact, jitter]
    rare_erased = jitter.clone()
    rare_erased[torch.isin(labels, ranks[-5:])] = centers[ranks[0]]
    # Each endpoint can independently pass 62/64 with different missing atoms.
    missing_zero = exact.clone()
    missing_jitter = jitter.clone()
    missing_zero[torch.isin(labels, ranks[-2:])] = centers[ranks[0]]
    missing_jitter[torch.isin(labels, ranks[-4:-2])] = centers[ranks[0]]
    # Both individually retain all atoms at low TV, but these opposite mass shifts disagree.
    flat = torch.arange(4096, dtype=torch.float64) / 4096 + 0.5 / 4096
    def opposite_mass(shift):
        altered = weights.double().clone()
        half = ranks[:32]
        rest = ranks[32:]
        altered[half] += shift * weights[half] / weights[half].sum()
        altered[rest] -= shift * weights[rest] / weights[rest].sum()
        return centers[torch.searchsorted(altered.cumsum(0), flat)]
    nonfinite = jitter.clone()
    nonfinite[0, 0] = float("nan")
    cases = {
        "target_laws": (exact, jitter, True),
        "jitter_only_missing_rare_atoms": (exact, rare_erased, False),
        "disjoint_missing_atoms": (missing_zero, missing_jitter, False),
        "opposite_mass_shifts": (opposite_mass(.09), opposite_mass(-.09), False),
        "identical_collapsed_endpoints": (exact[:1].expand_as(exact), exact[:1].expand_as(exact), False),
        "nonfinite_jitter": (exact, nonfinite, False),
    }
    controls = {}
    for name, (a, b, expected) in cases.items():
        result, _ = score_pair(a, b, refs)
        controls[name] = {"expected_pass": expected, **{k: result[k] for k in ("passed", "failed_bounds", "metrics")}}
    return controls


class MatchedCodebookFixture:
    api_components = ("GANTrainer", "Recipe", "init.deterministic_orthogonal_")

    def __init__(self, *, components, max_steps):
        self.limit = max_steps
        self.recipe = components.recipe
        self.device = components.device
        self.seed = components.streams.seed
        # Clone the resolved context BEFORE construction, so every named draw starts
        # at the same position in independent stream objects for the two trainers.
        self.contexts = {"zero": components, "jitter": deepcopy(components)}
        self.arms = {}
        model = SPEC["model"]
        for arm, context in self.contexts.items():
            gen = context.construct(lambda: SimpleMLPGenerator(
                z_dim=self.recipe.z_dim, hidden_dim=model["hidden"], n_hidden=model["layers"],
                out_dim=model["out_dim"]), component="generator")
            disc = context.construct(lambda: SimpleMLPDiscriminator(
                in_dim=model["in_dim"], hidden_dim=model["hidden"], n_hidden=model["layers"],
                fourier=model["fourier"]), component="discriminator")
            self.arms[arm] = context.build_trainer(gen.to(self.device), disc.to(self.device), max_steps=max_steps)
        self.trainer = self.arms["zero"]
        self.aux_trainers = {"jitter": self.arms["jitter"]}
        self.batch_hashes = {key: hashlib.sha256(b"").hexdigest() for key in ("labels", "zero", "jitter")}
        self.last_observation = None

    @property
    def completed_steps(self):
        return self.trainer.completed_steps

    @property
    def batch_sequence_sha256(self):
        return state_digest(self.batch_hashes)

    def _check_streams(self):
        # State-dependent trajectories may change *which* random operations run.
        # Refuse to interpret such a pair as a common-random-numbers comparison.
        for name in TRAINER_STREAM_BINDINGS:
            a = getattr(self.trainer, name, None)
            b = getattr(self.arms["jitter"], name, None)
            if (a is None) != (b is None) or (a is not None and not torch.equal(a.get_state(), b.get_state())):
                raise ValueError(f"paired trainer random streams diverged: {name}")

    def step(self):
        roles = ("training", "generator_training")
        draws = [paired_draw(self.recipe.batch_size, self.contexts["zero"].streams.generator(
            "data", component="target", purpose=purpose, device="cpu")) for purpose in roles]
        for ix, key in enumerate(("zero", "jitter", "labels")):
            h = hashlib.sha256(bytes.fromhex(self.batch_hashes[key]))
            for draw in draws:
                h.update(draw[ix].numpy().tobytes())
            self.batch_hashes[key] = h.hexdigest()
        updates = []
        for ix, trainer in enumerate(self.arms.values()):
            updates.append(trainer.step(draws[0][ix].to(self.device), generator_real=draws[1][ix].to(self.device)))
        self._check_streams()
        self.last_observation = None
        return updates[0]

    def observe(self, n=None, seed=None):
        del seed  # The checkpointed named evaluation stream owns all evaluation draws.
        count = SPEC["eval_samples"] if n is None else n
        outputs = [trainer.sample(count, ema=False, output_noise=False) for trainer in self.arms.values()]
        self._check_streams()
        ref = paired_draw(min(512, count), self.contexts["zero"].streams.generator(
            "eval", component="target", purpose="reference", device="cpu"))
        result, atoms = score_pair(*outputs, references=ref[:2])
        self.last_observation = {"step": self.completed_steps, "eval_samples_per_arm": count, "atoms": atoms}
        return result

    def endpoint_receipt(self):
        if self.last_observation is None:
            raise ValueError("an observation of the current iterate is required")
        return {**deepcopy(self.last_observation), "jitter_ratios": SPEC["jitter_ratios"],
                "batch_sha256": self.batch_hashes.copy(),
                "trainer_streams_sha256": {arm: {
                    name: state_digest(stream.get_state()) for name in TRAINER_STREAM_BINDINGS
                    if (stream := getattr(trainer, name, None)) is not None
                } for arm, trainer in self.arms.items()}}

    def state_dict(self):
        return {"schema": 1, "task": TASK_ID, "limit": self.limit, "batch_hashes": self.batch_hashes.copy(),
                "last_observation": deepcopy(self.last_observation),
                "endpoints": {arm: context.state_dict() for arm, context in self.contexts.items()}}

    def load_state_dict(self, state):
        if (state["schema"], state["task"], state["limit"]) != (1, TASK_ID, self.limit):
            raise ValueError("paired codebook checkpoint protocol mismatch")
        if set(state["endpoints"]) != set(self.arms) or set(state["batch_hashes"]) != set(self.batch_hashes):
            raise ValueError("paired codebook checkpoint is missing an endpoint or data sequence")
        for arm, context in self.contexts.items():
            context.load_state_dict(state["endpoints"][arm])
        if self.trainer.completed_steps != self.arms["jitter"].completed_steps:
            raise ValueError("paired codebook checkpoint update counts differ")
        self._check_streams()
        self.batch_hashes = state["batch_hashes"].copy()
        self.last_observation = deepcopy(state["last_observation"])


def build_case(case_id, *, components, max_steps, seed=0, device="cpu"):
    if case_id != TASK_ID or components.streams.seed != seed or torch.device(device) != components.device:
        raise ValueError("paired codebook construction differs from its resolved Forge context")
    return MatchedCodebookFixture(components=components, max_steps=max_steps)
