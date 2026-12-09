"""Prospective recovery of two fixed, rotated directions in a deep critic's eighth hidden layer."""
import hashlib
from copy import deepcopy

import torch

from experiments.forge.api import TRAINER_STREAM_BINDINGS
from experiments.forge.state import state_digest
from lib.toy_models import SimpleMLPDiscriminator, SimpleMLPGenerator

from .api_four_laws_4 import SPECS, sample_target_for_kind

TASK_ID = "rotated_critic_mode_recovery"
SOURCE_TASK = "fl_law42_swap_deep_critic_16l"
LAYER = "net.14.weight"
WIDTH = 64
ATTENUATIONS = (1 / 16, 1 / 8)
SPEC = {
    **{k: deepcopy(SPECS[SOURCE_TASK][k]) for k in (
        "model", "prior", "resources", "steps", "observations", "minimum_stable_checks")},
    "task_id": TASK_ID, "case_id": TASK_ID, "kind": TASK_ID, "eval_samples": 0,
    "goal": "Recover both fixed rotated weak modes of the eighth hidden layer in the paired deep critic while preserving conditioning.",
    "intervention": {"arm": "weak", "timing": "before_trainer_construction", "layer": LAYER,
                     "basis": "normalized_constant_and_alternating_walsh64_v1", "attenuations": list(ATTENUATIONS)},
    "sampling_law": "learned_parameter_measurement", "view_kind": "bar", "law": "law4.2",
}
THRESHOLDS = [
    ["min_weak_aligned_gain", ">=", 0.50],
    ["max_weak_orthogonal_gain", "<=", 0.25],
    ["min_bulk_singular_gain", ">=", 0.25],
    ["max_bulk_singular_gain", "<=", 2.0],
    ["complement_arm_difference", "<=", 0.50],
]
_BASIS = torch.ones(WIDTH, 2, dtype=torch.float64) / WIDTH**0.5
_BASIS[1::2, 1] *= -1
_COMPLEMENT = torch.eye(WIDTH, dtype=torch.float64) - _BASIS @ _BASIS.T


def _matrix(value):
    matrix = torch.as_tensor(value, dtype=torch.float64, device="cpu").detach()
    if matrix.shape != (WIDTH, WIDTH) or not matrix.isfinite().all():
        raise ValueError("a finite 64x64 critic layer matrix is required")
    return matrix


def attenuate(base, gains=ATTENUATIONS):
    """Modify only the two predeclared right directions, in float64 before one float32 rounding."""
    base = _matrix(base)
    return (base + ((base @ _BASIS) * (torch.tensor(gains, dtype=torch.float64) - 1)) @ _BASIS.T).float()


def _measure(base, weak, healthy):
    base, weak, healthy = map(_matrix, (base, weak, healthy))
    scale = torch.linalg.matrix_norm(base) / WIDTH**0.5
    gram = (base.T @ base) / scale.square()
    if not torch.allclose(gram, torch.eye(WIDTH, dtype=torch.float64), atol=2e-5, rtol=0):
        raise ValueError("healthy initial matrix must have the public flat singular spectrum")
    initial_outputs = base @ _BASIS
    left = initial_outputs / torch.linalg.vector_norm(initial_outputs, dim=0)
    weak_outputs = (weak @ _BASIS) / scale
    aligned = (left * weak_outputs).sum(dim=0)
    off_axis = torch.linalg.vector_norm(weak_outputs - left * aligned, dim=0)
    spectra = {arm: torch.linalg.svdvals(matrix) / scale for arm, matrix in (("weak", weak), ("healthy", healthy))}
    metrics = {
        "min_weak_aligned_gain": aligned.min().item(), "max_weak_orthogonal_gain": off_axis.max().item(),
        "min_bulk_singular_gain": min(v[-1].item() for v in spectra.values()),
        "max_bulk_singular_gain": max(v[0].item() for v in spectra.values()),
        "complement_arm_difference": (torch.linalg.matrix_norm((weak - healthy) @ _COMPLEMENT, ord=2) / scale).item(),
    }
    for i in range(2):
        metrics[f"mode_{i+1}_aligned_gain"] = aligned[i].item()
        metrics[f"mode_{i+1}_orthogonal_gain"] = off_axis[i].item()
    for arm, spectrum in spectra.items():
        metrics[f"{arm}_sigma_min"] = spectrum[-1].item()
        metrics[f"{arm}_sigma_max"] = spectrum[0].item()
    return metrics, aligned, spectra


def _score(base, weak, healthy):
    metrics, aligned, spectra = _measure(base, weak, healthy)
    failed = [name for name, op, bound in THRESHOLDS if
              (metrics[name] < bound if op == ">=" else metrics[name] > bound)]
    views = [
        {"kind": "bar", "title": "Gain along the two initial weak modes", "target": torch.ones(2),
         "samples": aligned, "xlabel": "Frozen mode index", "ylabel": "Signed gain / initial healthy scale"},
        {"kind": "bar", "title": "Live spectrum of the eighth hidden layer", "target": spectra["healthy"],
         "samples": spectra["weak"], "xlabel": "Singular value index (largest first)", "ylabel": "Relative gain",
         "caption": "Matched healthy and attenuated arms at the same training step."},
    ]
    return {"metrics": metrics, "passed": not failed, "failed_bounds": failed, "views": views}


def validate_initialization(initial):
    if initial["layer"] != LAYER or initial["attenuations"] != list(ATTENUATIONS):
        raise ValueError("changed rotated critic initialization contract")
    base, weak = _matrix(initial["healthy_matrix"]), _matrix(initial["weak_matrix"])
    if not torch.equal(attenuate(base).double(), weak):
        raise ValueError("observed initial intervention differs from the declared two weak modes")
    hashes = initial["arm_hashes"]
    if set(hashes) != {"weak", "healthy"} or any(set(item) != {"G", "D", "D_except_layer", "prior"}
                                                   for item in hashes.values()):
        raise ValueError("initial model-state digests missing")
    if not all(isinstance(v, str) and len(v) == 64 and len(bytes.fromhex(v)) == 32
               for arm in hashes.values() for v in arm.values()):
        raise ValueError("invalid model-state digest")
    for key in hashes["weak"]:
        if (hashes["weak"][key] == hashes["healthy"][key]) != (key != "D"):
            raise ValueError(f"unexpected initial arm difference for {key}")
    return base


def regrade_witness(initialization_evidence, witness):
    base = validate_initialization(initialization_evidence)
    if set(witness) != {"weak_matrix", "healthy_matrix"}:
        raise ValueError("missing or unknown terminal critic matrix")
    return _measure(base, witness["weak_matrix"], witness["healthy_matrix"])[0]


def controls():
    base = torch.eye(WIDTH, dtype=torch.float64)
    reversed_mode = attenuate(base, (-1, 1))
    rotated = base - _BASIS @ _BASIS.T + _BASIS.flip(1) @ _BASIS.T
    third = torch.ones(WIDTH, dtype=torch.float64) / WIDTH**0.5
    third.view(-1, 4)[:, 2:] *= -1
    damaged = base - torch.outer(third, third)
    cases = {
        "restored": (base, base, True), "unrecovered": (attenuate(base), base, False),
        "one_mode_only": (attenuate(base, (1., ATTENUATIONS[1])), base, False),
        "reversed_orientation": (reversed_mode, base, False), "rotated_left_basis": (rotated, base, False),
        "global_expansion": (2.5 * base, 2.5 * base, False), "damaged_complement": (damaged, base, False),
        "damaged_healthy_arm": (base, damaged, False),
        "complement_reflection": (base - 2 * torch.outer(third, third), base, False),
        "off_axis_shear": (base + 0.4 * torch.outer(third, _BASIS[:, 0]), base, False),
    }
    results = {}
    for key, (weak, healthy, expected) in cases.items():
        scored = _score(base, weak, healthy)
        results[key] = {"expected_pass": expected, **{k: scored[k] for k in ("passed", "failed_bounds", "metrics")}}
    return results


class RotatedCriticPair:
    api_components = ("GANTrainer", "Recipe", "init.deterministic_orthogonal_")

    def __init__(self, components, limit):
        self.limit = limit
        self.device = components.device
        self.recipe = components.recipe
        self.contexts = {"weak": components, "healthy": deepcopy(components)}
        self.arms = {}
        self.initialization_evidence = {"layer": LAYER, "attenuations": list(ATTENUATIONS), "arm_hashes": {}}
        model = SPEC["model"]
        for arm, context in self.contexts.items():
            gen = context.construct(lambda: SimpleMLPGenerator(z_dim=self.recipe.z_dim, hidden_dim=model["g_hidden"],
                n_hidden=model["g_layers"], out_dim=model["out_dim"]), component="generator").to(self.device)
            disc = context.construct(lambda: SimpleMLPDiscriminator(in_dim=model["out_dim"], hidden_dim=model["d_hidden"],
                n_hidden=model["d_layers"], fourier=model["fourier"]), component="discriminator").to(self.device)
            context.initialize(gen, component="generator")
            context.initialize(disc, component="discriminator")
            matrix = disc.get_parameter(LAYER)
            if arm == "weak":
                with torch.no_grad():
                    matrix.copy_(attenuate(matrix))
                record = context.initialization["discriminator"]
                record["public_base_state_sha256"] = record["initial_state_sha256"]
                record["initial_state_sha256"] = state_digest(disc.state_dict())
                record["task_initialization_transform"] = {"layer": LAYER, "attenuations": list(ATTENUATIONS),
                                                             "right_basis": SPEC["intervention"]["basis"]}
            trainer = context.build_trainer(gen, disc, initialize=False, max_steps=limit)
            self.arms[arm] = trainer
            self.initialization_evidence[f"{arm}_matrix"] = matrix.detach().cpu().tolist()
            self.initialization_evidence["arm_hashes"][arm] = {
                "G": state_digest(trainer.G.state_dict()), "D": state_digest(trainer.D.state_dict()),
                "prior": state_digest(trainer.prior.state_dict()),
                "D_except_layer": state_digest({k: v for k, v in trainer.D.state_dict().items() if k != LAYER})}
        validate_initialization(self.initialization_evidence)
        self.trainer = self.arms["weak"]
        self.aux_trainers = {"healthy": self.arms["healthy"]}
        self.batch_sequence_sha256 = hashlib.sha256(b"").hexdigest()
        self.data_rng = components.streams.generator("data", component="target", purpose="training", device="cpu")

    @property
    def completed_steps(self):
        return self.trainer.completed_steps

    def _check_streams(self):
        for name in TRAINER_STREAM_BINDINGS:
            a, b = (getattr(trainer, name, None) for trainer in self.arms.values())
            if (a is None) != (b is None) or a is not None and not torch.equal(a.get_state(), b.get_state()):
                raise ValueError(f"paired trainer random streams diverged at {name}")

    def step(self):
        batch = sample_target_for_kind(SOURCE_TASK, self.recipe.batch_size, self.data_rng)
        digest = hashlib.sha256(bytes.fromhex(self.batch_sequence_sha256))
        digest.update(batch.contiguous().numpy().tobytes())
        self.batch_sequence_sha256 = digest.hexdigest()
        batch = batch.to(self.device)
        updates = [trainer.step(batch) for trainer in self.arms.values()]
        self._check_streams()
        return updates[0]

    def observe(self):
        matrices = {k: trainer.D.get_parameter(LAYER).detach().cpu().tolist() for k, trainer in self.arms.items()}
        return (_score(self.initialization_evidence["healthy_matrix"], matrices["weak"], matrices["healthy"]),
                {f"{arm}_matrix": value for arm, value in matrices.items()})

    def state_dict(self):
        return {"schema": 1, "task_id": TASK_ID, "limit": self.limit, "batch_sequence_sha256": self.batch_sequence_sha256,
                "initialization_digest": state_digest(self.initialization_evidence),
                "arms": {arm: context.state_dict() for arm, context in self.contexts.items()}}

    def load_state_dict(self, state):
        if set(state) != set(self.state_dict()) or state["schema"] != 1 or state["task_id"] != TASK_ID or \
           state["limit"] != self.limit or state["initialization_digest"] != state_digest(self.initialization_evidence):
            raise ValueError("rotated critic protocol or initialization mismatch")
        if set(state["arms"]) != set(self.arms) or len(bytes.fromhex(state["batch_sequence_sha256"])) != 32:
            raise ValueError("incomplete rotated critic checkpoint")
        for arm, context in self.contexts.items():
            context.load_state_dict(state["arms"][arm])
        if len({arm.completed_steps for arm in self.arms.values()}) != 1:
            raise ValueError("paired critic checkpoint contains different step counts")
        self._check_streams()
        self.batch_sequence_sha256 = state["batch_sequence_sha256"]


def build_case(kind, *, components, max_steps, seed=0, device="cpu"):
    if kind != TASK_ID or components.streams.seed != seed or torch.device(device) != components.device:
        raise ValueError("rotated critic construction differs from the resolved context")
    return RotatedCriticPair(components, max_steps)
