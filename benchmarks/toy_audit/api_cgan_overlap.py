"""Public-API conditional GAN benchmark on 4 overlapping 2D Gaussian classes.

Evaluates Projection Conditional Discriminator (Miyato & Koyama, ICLR 2018) and
Unary Conditional Discriminator (UCD, particlegan/conditioning.py) against
AC-GAN boundary repulsion and within-class variance truncation (Odena et al., ICML 2017).
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from particlegan import (
    InputNoise,
    ManipulatedPrior,
    MoGParticlePrior,
    ParticlePrior,
    Recipe,
    UpdatePolicy,
    bind_formulation_records,
    critic_g_step_mode,
    get_recipe,
    init,
    scale_learning_rates,
    ucd_labels,
    ucd_loss,
    unwrap_prior,
)
from particlegan.conditioning import UCD
from particlegan.optim.constraint_geometry import constraint_geometry_backward
from .reproducibility import DEFAULT_SEED, construction_rng

VERSION = "cgan-overlap-v2"
CASE_ID = "api-cgan-overlapping-classes"
KIND = "cgan_overlapping_classes"
NUM_CLASSES = 4
SIGMA = 0.35
SIGMA_SQ = SIGMA ** 2
OVERLAP_HALF_WIDTH = 0.35
PRIOR_SIGMA = 0.025
CLASS_CENTERS = (
    (-0.50, -0.50),
    (-0.50, +0.50),
    (+0.50, -0.50),
    (+0.50, +0.50),
)

_NO_EMA_FORMULATIONS = frozenset({
    "bispf",
    "empf",
    "rhbi",
    "t1_coupling",
    "t2_secant",
    "rgdt",
    "t4_nash",
    "t4_nash_v3",
    "unified",
    "unified_v4",
    "unified_v11",
    "unified_v15",
    "r4_autograd_critic",
    "cond_fiber",
    "axiom",
    "minimal",
})

HOST_DEFINITION = {
    "case_id": CASE_ID,
    "target": "4 overlapping 2D Gaussian classes",
    "centers": [list(c) for c in CLASS_CENTERS],
    "sigma": SIGMA,
    "overlap_half_width": OVERLAP_HALF_WIDTH,
    "num_classes": NUM_CLASSES,
    "resources": {
        "num_particles": 256,
        "z_dim": 2,
        "batch_size": 256,
    },
    "model": {
        "family": "projection_ucd_cgan",
        "generator": "conditional_mlp_6_128_128_2",
        "discriminator": "projection_ucd_2_128_128_4",
    },
    "steps": 3000,
    "eval_samples": 4096,
}

THRESHOLDS = [
    ["classes_covered", "==", 4],
    ["class_mass_tv", "<=", 0.08],
    ["mean_center_err", "<=", 0.12],
    ["min_cov_eig_ratio", ">=", 0.60],
    ["max_cov_eig_ratio", "<=", 1.50],
    ["overlap_density_ratio", ">=", 0.55],
]

_CASES = [
    {
        "id": CASE_ID,
        "legacy_ids": ["pr231"],
        "title": "Conditional GAN on 4 overlapping 2D Gaussian classes (Projection Discriminator / UCD)",
        "goal": (
            "Fit 4 overlapping 2D Gaussian classes (centers at (+-0.50, +-0.50), sigma=0.35) "
            "using a Projection Conditional Discriminator D(x, y) = psi(phi(x)) + <phi(x), V y> "
            "dispatched through particlegan.conditioning.UCD without AC-GAN boundary repulsion "
            "or variance truncation."
        ),
        "kind": KIND,
        "scope": (
            "Prospective public-API conditional GAN benchmark based on Miyato & Koyama (ICLR 2018) "
            "and Odena et al. (ICML 2017), evaluating per-class coverage, mass balance, center accuracy, "
            "within-class covariance spectrum, and central overlap density in [-0.35, 0.35]^2."
        ),
        "default_steps": 3000,
        "batch_size": 256,
        "eval_samples": 4096,
        "default_recipe": "bispf",
        "protocol_seed": DEFAULT_SEED,
        "terminal_observations": 5,
        "evaluation_observations": 24,
        "sampling": (
            "4 uniform 2D Gaussian classes at (-0.5,-0.5), (-0.5,0.5), (0.5,-0.5), (0.5,0.5) "
            "with isotropic sigma=0.35; 256-particle MoGParticlePrior (z_dim=2, sigma=0.025) "
            "paired with class y = i mod 4; live clean sampling without output noise"
        ),
        "thresholds": {
            "classes_covered": 4,
            "class_mass_tv_max": 0.08,
            "mean_center_err_max": 0.12,
            "min_cov_eig_ratio_min": 0.60,
            "max_cov_eig_ratio_max": 1.50,
            "overlap_density_ratio_min": 0.55,
        },
        "host_definition": deepcopy(HOST_DEFINITION),
    }
]


def _first_tensor_output(out):
    return out[0] if isinstance(out, tuple) else out


def _seed_int(label: str, seed: int) -> int:
    digest = hashlib.sha256(f"{label}:{int(seed)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


def list_cases():
    return deepcopy(_CASES)


def class_centers(device="cpu", dtype=torch.float32) -> torch.Tensor:
    return torch.tensor(CLASS_CENTERS, device=device, dtype=dtype)


def true_overlap_fraction(
    centers: torch.Tensor | None = None,
    sigma: float = SIGMA,
    half_width: float = OVERLAP_HALF_WIDTH,
) -> float:
    """Exact analytical target fraction falling inside [-half_width, half_width]^2."""
    if centers is None:
        centers = class_centers(device="cpu", dtype=torch.float64)
    else:
        centers = centers.detach().cpu().to(dtype=torch.float64)
    s_sqrt2 = float(sigma) * math.sqrt(2.0)
    probs = []
    for c in range(len(centers)):
        mux, muy = float(centers[c, 0].item()), float(centers[c, 1].item())
        px = 0.5 * (math.erf((half_width - mux) / s_sqrt2) - math.erf((-half_width - mux) / s_sqrt2))
        py = 0.5 * (math.erf((half_width - muy) / s_sqrt2) - math.erf((-half_width - muy) / s_sqrt2))
        probs.append(px * py)
    return float(sum(probs) / max(len(probs), 1))


@torch.no_grad()
def score_cgan_overlap(
    samples: torch.Tensor,
    labels: torch.Tensor | None = None,
    target: torch.Tensor | None = None,
    target_labels: torch.Tensor | None = None,
    *,
    centers: torch.Tensor | None = None,
    sigma: float = SIGMA,
    overlap_half_width: float = OVERLAP_HALF_WIDTH,
) -> dict:
    """Evaluate N=4096 class-conditioned 2D samples (x, y) against the overlapping 4-class target law."""
    del target_labels
    if centers is None:
        centers = class_centers(device=samples.device, dtype=torch.float32)
    else:
        centers = centers.to(device=samples.device, dtype=torch.float32)
    num_classes = len(centers)

    if labels is None:
        labels = torch.arange(len(samples), device=samples.device, dtype=torch.long) % num_classes
    elif labels.ndim == 2:
        labels = labels.argmax(dim=1).to(device=samples.device, dtype=torch.long)
    else:
        labels = labels.to(device=samples.device, dtype=torch.long)

    if (
        samples.ndim != 2
        or samples.shape[1] != 2
        or len(samples) == 0
        or len(labels) != len(samples)
        or not bool(torch.isfinite(samples).all())
        or not bool(((labels >= 0) & (labels < num_classes)).all())
    ):
        metrics = {
            "classes_covered": 0,
            "class_mass_tv": 1.0,
            "mean_center_err": float("inf"),
            "min_cov_eig_ratio": 0.0,
            "max_cov_eig_ratio": float("inf"),
            "overlap_density_ratio": 0.0,
        }
        return {
            "passed": False,
            "failed_bounds": [
                "classes_covered",
                "class_mass_tv",
                "mean_center_err",
                "min_cov_eig_ratio",
                "max_cov_eig_ratio",
                "overlap_density_ratio",
                "nonfinite_output",
            ],
            "metrics": metrics,
            "views": [],
        }

    x = samples.detach().float()
    y = labels.detach().long()
    sigma_sq = float(sigma) ** 2

    # 1. Per-class coverage: >= 500 samples within 3.5 * sigma of true class center mu_y
    dist_own = (x - centers[y]).norm(dim=1)
    in_support = dist_own <= (3.5 * float(sigma))
    support_counts = torch.bincount(y[in_support], minlength=num_classes)
    classes_covered = int((support_counts >= 500).sum().item())

    # 2. Class mass TV from uniform 1/4 (checks both label balance and spatial quadrant balance)
    label_counts = torch.bincount(y, minlength=num_classes).float()
    label_props = label_counts / label_counts.sum().clamp_min(1.0)
    tv_label = float(0.5 * (label_props - 1.0 / num_classes).abs().sum().item())

    nearest_idx = torch.cdist(x, centers).argmin(dim=1)
    nearest_counts = torch.bincount(nearest_idx, minlength=num_classes).float()
    nearest_props = nearest_counts / nearest_counts.sum().clamp_min(1.0)
    tv_nearest = float(0.5 * (nearest_props - 1.0 / num_classes).abs().sum().item())
    class_mass_tv = max(tv_label, tv_nearest)

    # 3. Per-class empirical mean error and covariance eigenvalue ratios
    center_errs = []
    all_eig_ratios = []
    for c in range(num_classes):
        x_c = x[y == c]
        if len(x_c) == 0:
            center_errs.append(float("inf"))
            all_eig_ratios.extend([0.0, float("inf")])
            continue
        mu_hat = x_c.mean(dim=0)
        center_errs.append(float((mu_hat - centers[c]).norm().item()))
        if len(x_c) < 3:
            all_eig_ratios.extend([0.0, float("inf")])
        else:
            cov_c = torch.cov(x_c.T, correction=1)
            eigs = torch.linalg.eigvalsh(cov_c.double()) / sigma_sq
            all_eig_ratios.extend([float(eigs[0].item()), float(eigs[1].item())])

    mean_center_err = float(sum(center_errs) / num_classes)
    min_cov_eig_ratio = float(min(all_eig_ratios))
    max_cov_eig_ratio = float(max(all_eig_ratios))

    # 4. Central overlap density ratio in [-overlap_half_width, overlap_half_width]^2
    in_box = (x[:, 0].abs() <= overlap_half_width) & (x[:, 1].abs() <= overlap_half_width)
    gen_overlap_frac = float(in_box.float().mean().item())
    ref_overlap_frac = true_overlap_fraction(centers=centers, sigma=sigma, half_width=overlap_half_width)
    overlap_density_ratio = float(min(1.5, gen_overlap_frac / max(ref_overlap_frac, 1e-8)))

    metrics = {
        "classes_covered": classes_covered,
        "class_mass_tv": class_mass_tv,
        "mean_center_err": mean_center_err,
        "min_cov_eig_ratio": min_cov_eig_ratio,
        "max_cov_eig_ratio": max_cov_eig_ratio,
        "overlap_density_ratio": overlap_density_ratio,
    }

    failed_bounds = []
    if metrics["classes_covered"] != 4:
        failed_bounds.append("classes_covered")
    if not math.isfinite(metrics["class_mass_tv"]) or metrics["class_mass_tv"] > 0.08:
        failed_bounds.append("class_mass_tv")
    if not math.isfinite(metrics["mean_center_err"]) or metrics["mean_center_err"] > 0.12:
        failed_bounds.append("mean_center_err")
    if not math.isfinite(metrics["min_cov_eig_ratio"]) or metrics["min_cov_eig_ratio"] < 0.60:
        failed_bounds.append("min_cov_eig_ratio")
    if not math.isfinite(metrics["max_cov_eig_ratio"]) or metrics["max_cov_eig_ratio"] > 1.50:
        failed_bounds.append("max_cov_eig_ratio")
    if not math.isfinite(metrics["overlap_density_ratio"]) or metrics["overlap_density_ratio"] < 0.55:
        failed_bounds.append("overlap_density_ratio")

    if target is None:
        ref_rng = torch.Generator(device="cpu").manual_seed(99123)
        ref_y = torch.arange(len(x), dtype=torch.long) % num_classes
        target = centers.detach().cpu()[ref_y] + float(sigma) * torch.randn(len(x), 2, generator=ref_rng)
    else:
        target = target.detach().cpu()

    x_cpu = x.detach().cpu()
    views = [
        {
            "kind": "scatter",
            "title": "Conditional generation vs 4 overlapping Gaussian classes",
            "target": target,
            "samples": x_cpu,
            "xlabel": "x",
            "ylabel": "y",
        },
        {
            "kind": "scatter",
            "title": "Central overlap zone [-0.35, 0.35]^2 (Bayes decision boundary)",
            "target": target,
            "samples": x_cpu,
            "xlim": [-0.65, 0.65],
            "ylim": [-0.65, 0.65],
            "xlabel": "x",
            "ylabel": "y",
        },
        {
            "kind": "bar",
            "title": "Class mass distribution",
            "target": torch.full((num_classes,), 1.0 / num_classes),
            "samples": (support_counts.float() / support_counts.sum().clamp_min(1.0)).detach().cpu(),
            "xlabel": "class",
            "ylabel": "mass",
        },
    ]
    return {
        "metrics": metrics,
        "passed": len(failed_bounds) == 0,
        "failed_bounds": sorted(set(failed_bounds)),
        "views": views,
    }


@torch.no_grad()
def cgan_overlap_oracle_controls() -> dict[str, dict]:
    """Deterministic Level-1 oracle and Level-3 destructive controls for scorer verification."""
    centers = class_centers(device="cpu", dtype=torch.float32)
    rng = torch.Generator(device="cpu").manual_seed(20261128)
    n = 4096
    labels = torch.arange(n, dtype=torch.long) % NUM_CLASSES
    clean = centers[labels] + SIGMA * torch.randn(n, 2, generator=rng)

    controls = {}

    def _rec(name: str, samples: torch.Tensor, y: torch.Tensor, expected_pass: bool) -> None:
        obs = score_cgan_overlap(samples, y, centers=centers, sigma=SIGMA)
        controls[name] = {
            "expected_pass": expected_pass,
            "passed": obs["passed"],
            "failed_bounds": obs["failed_bounds"],
            "metrics": obs["metrics"],
        }

    _rec("oracle_clean", clean, labels, True)

    missing = clean.clone()
    missing[labels == 3] = torch.tensor([-3.0, -3.0])
    _rec("missing_class", missing, labels, False)

    skewed_y = torch.cat([
        torch.zeros(2048, dtype=torch.long),
        torch.ones(682, dtype=torch.long),
        torch.full((683,), 2, dtype=torch.long),
        torch.full((683,), 3, dtype=torch.long),
    ])
    _rec("skewed_mass", centers[skewed_y] + SIGMA * torch.randn(n, 2, generator=rng), skewed_y, False)

    _rec("shifted_centers", clean + 0.25, labels, False)

    acgan = (centers * 1.70)[labels] + 0.12 * torch.randn(n, 2, generator=rng)
    _rec("acgan_boundary_repulsion", acgan, labels, False)

    trunc = centers[labels] + 0.20 * torch.randn(n, 2, generator=rng)
    _rec("variance_truncation", trunc, labels, False)

    wide = centers[labels] + 0.50 * torch.randn(n, 2, generator=rng)
    _rec("variance_explosion", wide, labels, False)

    hollow = clean.clone()
    in_box = (hollow[:, 0].abs() <= OVERLAP_HALF_WIDTH) & (hollow[:, 1].abs() <= OVERLAP_HALF_WIDTH)
    hollow[in_box] = centers[labels[in_box]] * 1.5
    _rec("hollow_overlap", hollow, labels, False)

    bad = clean.clone()
    bad[0, 0] = float("nan")
    _rec("nonfinite", bad, labels, False)

    return controls


class ConditionalGenerator(nn.Module):
    """Conditional Generator G(z, one_hot(y, 4)): R^{2+4=6} -> R^2."""

    def __init__(self, z_dim: int = 2, num_classes: int = NUM_CLASSES, out_dim: int = 2, hidden: int = 128):
        super().__init__()
        self.z_dim = int(z_dim)
        self.num_classes = int(num_classes)
        self.out_dim = int(out_dim)
        self.hidden = int(hidden)
        self.net = nn.Sequential(
            nn.Linear(self.z_dim + self.num_classes, self.hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(self.hidden, self.hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(self.hidden, self.out_dim),
        )

    def forward(self, z_or_pair: torch.Tensor, y_onehot: torch.Tensor | None = None) -> torch.Tensor:
        if y_onehot is not None:
            if y_onehot.dtype in (torch.int32, torch.int64):
                y_onehot = F.one_hot(y_onehot.long(), num_classes=self.num_classes).to(dtype=z_or_pair.dtype)
            inp = torch.cat([z_or_pair, y_onehot], dim=1)
        elif z_or_pair.shape[1] == self.z_dim + self.num_classes:
            inp = z_or_pair
        elif z_or_pair.shape[1] == self.z_dim:
            y = torch.arange(len(z_or_pair), device=z_or_pair.device, dtype=torch.long) % self.num_classes
            inp = torch.cat([z_or_pair, F.one_hot(y, num_classes=self.num_classes).to(dtype=z_or_pair.dtype)], dim=1)
        else:
            raise ValueError(f"unexpected generator input shape {tuple(z_or_pair.shape)}")
        return self.net(inp)


class ProjectionConditionalDiscriminator(nn.Module):
    """Projection Conditional Discriminator D(x, y) = psi(phi(x)) + <phi(x), V y>.

    Miyato & Koyama (ICLR 2018): models the log density ratio directly via an inner
    product between the feature trunk phi(x) in R^{128} and class embedding V y,
    preserving within-class variance in overlapping density regions. Also exposes
    per-class logits for UCD supervision (particlegan.conditioning).
    """

    def __init__(self, x_dim: int = 2, num_classes: int = NUM_CLASSES, hidden: int = 128):
        super().__init__()
        self.x_dim = int(x_dim)
        self.num_classes = int(num_classes)
        self.hidden = int(hidden)
        self.phi = nn.Sequential(
            nn.Linear(self.x_dim, self.hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(self.hidden, self.hidden),
            nn.LeakyReLU(0.2),
        )
        self.psi = nn.Linear(self.hidden, 1)
        self.V = nn.Linear(self.num_classes, self.hidden, bias=False)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.phi(x)

    def class_logits(self, x: torch.Tensor) -> torch.Tensor:
        h = self.phi(x)
        return self.psi(h) + h @ self.V.weight

    def forward(self, x_or_pair: torch.Tensor, y_onehot: torch.Tensor | None = None) -> torch.Tensor:
        if y_onehot is None:
            if x_or_pair.shape[1] != self.x_dim + self.num_classes:
                raise ValueError(
                    f"expected concatenated [x, y_onehot] of width {self.x_dim + self.num_classes}, "
                    f"got {tuple(x_or_pair.shape)}"
                )
            x = x_or_pair[:, : self.x_dim]
            y_onehot = x_or_pair[:, self.x_dim :]
        else:
            x = x_or_pair
            if y_onehot.dtype in (torch.int32, torch.int64):
                y_onehot = F.one_hot(y_onehot.long(), num_classes=self.num_classes).to(dtype=x.dtype)
        h = self.phi(x)
        scalar = self.psi(h).squeeze(-1)
        proj = (h * self.V(y_onehot)).sum(dim=1)
        return scalar + proj


class ProjectionUCDDiscriminator(nn.Module):
    """Projection Conditional Discriminator dispatched through particlegan.conditioning.UCD.

    Produces ``(scores, class_logits)`` where ``scores == psi(phi(x)) + <phi(x), V y>``
    is computed by ``particlegan.conditioning.UCD(projection.class_logits, num_classes=4)``.
    Keeping ``x`` (continuous 2D) and ``y`` (discrete class index) separate lets every
    public critic penalty differentiate only with respect to continuous ``x`` and lets
    class-conditional formulations observe discrete ``y`` natively.
    """

    def __init__(self, x_dim: int = 2, num_classes: int = NUM_CLASSES, hidden: int = 128):
        super().__init__()
        self.x_dim = int(x_dim)
        self.num_classes = int(num_classes)
        self.hidden = int(hidden)
        self.projection = ProjectionConditionalDiscriminator(
            x_dim=self.x_dim,
            num_classes=self.num_classes,
            hidden=self.hidden,
        )
        self.ucd = UCD(self.projection.class_logits, num_classes=self.num_classes, validate_args=False)

    def class_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection.class_logits(x)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if y.ndim == 2:
            y = y.argmax(dim=1)
        return self.ucd(x, y.long())


def build_models_for_spec(spec: dict | None = None) -> tuple[ConditionalGenerator, ProjectionUCDDiscriminator]:
    spec = HOST_DEFINITION if spec is None else spec
    res = spec["resources"]
    num_classes = int(spec["num_classes"])
    z_dim = int(res["z_dim"])
    g = ConditionalGenerator(z_dim=z_dim, num_classes=num_classes, out_dim=2, hidden=128)
    d = ProjectionUCDDiscriminator(x_dim=2, num_classes=num_classes, hidden=128)
    return g, d


def _resolve_recipe(case: dict, recipe_name: str | None = "bispf", recipe: Recipe | str | None = None) -> Recipe:
    if isinstance(recipe, Recipe):
        return recipe
    selected = recipe if isinstance(recipe, str) else (recipe_name or case.get("default_recipe", "bispf"))
    overrides = {
        "batch_size": case.get("batch_size", 256),
        "z_dim": 2,
        "num_particles": 256,
    }
    if selected not in ("e22", "atlas", "e22_routed"):
        overrides["total_steps"] = case.get("default_steps", 3000)
    return get_recipe(selected, **overrides)


class CGANOverlapFixture:
    api_components = (
        "particlegan.Recipe",
        "particlegan.Recipe.make_prior",
        "particlegan.Recipe.make_optimizers",
        "particlegan.Recipe.make_loss",
        "particlegan.Recipe.make_critic_penalty",
        "particlegan.Recipe.make_prior_regularizer",
        "particlegan.Recipe.prior_regularization",
        "particlegan.bind_formulation_records",
        "particlegan.UpdatePolicy",
        "particlegan.InputNoise",
        "particlegan.conditioning.UCD",
        "particlegan.conditioning.ucd_loss",
        "particlegan.init",
    )

    def __init__(
        self,
        case: dict | None = None,
        *,
        recipe_name: str | None = "bispf",
        recipe: Recipe | str | None = None,
        prior: nn.Module | None = None,
        device: str | torch.device = "cpu",
        seed: int = DEFAULT_SEED,
        max_steps: int | None = None,
        components: Any = None,
    ):
        self.metadata = deepcopy(_CASES[0] if case is None else case)
        self.case = self.metadata
        self.case_id = self.metadata["id"]
        self.spec = deepcopy(HOST_DEFINITION)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.num_classes = NUM_CLASSES
        self.sigma = SIGMA
        self.limit = self.metadata["default_steps"] if max_steps is None else max_steps
        if type(self.limit) is not int or not 0 < self.limit <= self.metadata["default_steps"]:
            raise ValueError("max_steps must be in the declared budget")

        self._public_components = components is not None
        self.centers = class_centers(device=self.device, dtype=torch.float32)
        self.transport = None

        if components is not None:
            self.recipe = components.recipe
            res = self.spec["resources"]
            if (
                self.recipe.model != "gan"
                or self.recipe.conditioning not in ("scalar", "ucd")
                or self.recipe.encoder_mode != "none"
                or self.recipe.row_policy != "independent"
            ):
                raise ValueError(
                    "cgan_overlapping_classes requires model='gan', conditioning in {'scalar', 'ucd'}, "
                    "encoder_mode='none', row_policy='independent'"
                )
            if self.recipe.prior_code_law != "table":
                raise ValueError("cgan_overlapping_classes requires Recipe.prior_code_law == 'table'")
            if (self.recipe.num_particles, self.recipe.z_dim, self.recipe.batch_size) != (
                int(res["num_particles"]),
                int(res["z_dim"]),
                int(res["batch_size"]),
            ):
                raise ValueError("cgan_overlapping_classes resources contradict the frozen host specification")

            if self.recipe.kinetic_transport_weight or self.recipe.kinetic_transport_local_weight:
                if components.component_transport != "output_marginal_v1":
                    raise ValueError("cgan_overlapping_classes transport requires output_marginal_v1 consumer")
                from particlegan.conditional_transport import OutputMarginalTransport
                self.transport = OutputMarginalTransport(self.recipe)

            devices = (
                [self.device.index if self.device.index is not None else torch.cuda.current_device()]
                if self.device.type == "cuda"
                else []
            )
            with torch.random.fork_rng(devices=devices):
                self.G = components.construct(
                    lambda: build_models_for_spec(self.spec)[0], component="generator"
                ).to(self.device)
                self.D = components.construct(
                    lambda: build_models_for_spec(self.spec)[1], component="discriminator"
                ).to(self.device)
                components.initialize(self.G, component="generator")
                components.initialize(self.D, component="discriminator")
                self.prior = components.build_prior()
                if type(unwrap_prior(self.prior)) is not MoGParticlePrior:
                    raise ValueError("cgan_overlapping_classes requires a MoGParticlePrior")

                ema_critic = (
                    None
                    if self.recipe.effective_critic_formulation in _NO_EMA_FORMULATIONS
                    else deepcopy(self.D)
                )
                self.opt_g, self.opt_d = self.recipe.make_optimizers(
                    self.G,
                    self.D,
                    self.prior,
                    ema_critic=ema_critic,
                )
                self.loss = self.recipe.make_loss()
                self.regularizer = self.recipe.make_prior_regularizer(prior=self.prior, reference=self.prior)
                self.penalty = self.recipe.make_critic_penalty(
                    self.opt_d,
                    collect_stats=True,
                    output=_first_tensor_output,
                )
                bind_formulation_records(
                    self.recipe,
                    self.opt_d,
                    self.loss,
                    self.regularizer,
                    generator=self.G,
                )
                policy_streams = {
                    "latent_generator": components.streams.generator("prior", component="latent", purpose="indices"),
                    "penalty_generator": components.streams.generator("noise", component="penalty", purpose="training"),
                    "eval_generator": components.streams.generator("eval", component="sampler", purpose="samples"),
                    "noise_generator": components.streams.generator("noise", component="generator", purpose="output"),
                }
                self.policy = UpdatePolicy(
                    self.recipe,
                    self.G,
                    self.D,
                    prior=self.prior,
                    generator_optimizer=self.opt_g,
                    critic_optimizer=self.opt_d,
                    row_semantics="conditional",
                    seed=self.seed,
                    penalty=self.penalty,
                    streams=policy_streams,
                )
                self.prior_noise_rng = components.streams.generator("noise", component="prior", purpose="gaussian")
                self.input_noise_generator = components.streams.generator("noise", component="critic", purpose="input")
                self.noisy_critic = InputNoise(self.D, generator=self.input_noise_generator)

            self.data_rng = components.streams.generator("data", component="target", purpose="training", device="cpu")
            self.generator_data_rng = components.streams.generator(
                "data", component="generator_target", purpose="training", device="cpu"
            )
            self.eval_rng = components.streams.generator("eval", component="live", purpose="samples")
            self.eval_noise_rng = components.streams.generator("eval", component="live", purpose="prior_noise")
            self.eval_target_rng = components.streams.generator(
                "eval", component="live", purpose="target_reference", device="cpu"
            )
            self.batch_sequence_sha256 = hashlib.sha256(b"api-cgan-overlap-batches-v2").hexdigest()
            self.last_losses: dict[str, float] = {}
            self.metadata["checkpoint_capabilities"] = {
                "round_trip": True,
                "preserves_rng": True,
                "owner": "UpdatePolicy.state_dict + prior_regularizer + transport + caller RNGs",
            }
            return

        # Standalone backward-compatible construction path
        self._standalone_steps = 0
        self.policy = None
        self.recipe = _resolve_recipe(self.metadata, recipe_name=recipe_name, recipe=recipe)
        with construction_rng(self.seed, self.device):
            self.G, self.D = build_models_for_spec(self.spec)
            self.G = self.G.to(self.device)
            self.D = self.D.to(self.device)
            if prior is None:
                prior_init_rng = torch.Generator(device=self.device).manual_seed(self.seed + 50)
                self.prior = ParticlePrior(
                    num_particles=256,
                    z_dim=2,
                    init_std=0.5,
                    device=self.device,
                    generator=prior_init_rng,
                ).to(self.device)
                init.deterministic_orthogonal_(self.prior, seed=self.seed + 3)
            else:
                self.prior = prior.to(self.device)
            init.deterministic_orthogonal_(self.G, seed=self.seed + 1)
            init.deterministic_orthogonal_(self.D, seed=self.seed + 2)

        self.data_rng = torch.Generator(device=self.device).manual_seed(self.seed + 101)
        self.generator_data_rng = torch.Generator(device=self.device).manual_seed(self.seed + 102)
        self.latent_rng = torch.Generator(device=self.device).manual_seed(self.seed + 103)
        self.noise_rng = torch.Generator(device=self.device).manual_seed(self.seed + 104)
        self.eval_rng = torch.Generator(device=self.device).manual_seed(self.seed + 105)
        self.input_noise_generator = torch.Generator(device=self.device).manual_seed(self.seed + 106)
        self.noisy_critic = InputNoise(self.D, generator=self.input_noise_generator)
        self.batch_sequence_sha256 = hashlib.sha256(b"api-cgan-overlap-batches-v2").hexdigest()
        self.last_losses = {}
        self.rebind_trainer(self.recipe, prior=self.prior)

    @property
    def completed_steps(self) -> int:
        if self.policy is not None:
            return self.policy.completed_steps
        return self._standalone_steps

    @completed_steps.setter
    def completed_steps(self, value: int) -> None:
        if self.policy is not None:
            raise AttributeError("completed_steps is owned by UpdatePolicy in public_components mode")
        self._standalone_steps = int(value)

    def rebind_trainer(self, recipe: Recipe | str, prior: nn.Module | None = None):
        """Rebind the standalone fixture to any ParticleGAN Recipe and optional prior."""
        if self._public_components:
            raise RuntimeError("public_components CGANOverlapFixture does not rebind trainers post-construction")
        self.recipe = _resolve_recipe(self.metadata, recipe_name=None, recipe=recipe)
        if prior is not None:
            self.prior = prior.to(self.device)
        base_prior = unwrap_prior(self.prior)
        if self.recipe.prior_update == "learned" and hasattr(base_prior, "z") and not isinstance(base_prior.z, nn.Parameter):
            z_data = base_prior.z.detach().clone()
            del base_prior.z
            base_prior.register_parameter("z", nn.Parameter(z_data))

        ema_critic = (
            None
            if self.recipe.effective_critic_formulation in _NO_EMA_FORMULATIONS
            else deepcopy(self.D)
        )
        self.opt_g, self.opt_d = self.recipe.make_optimizers(
            self.G,
            self.D,
            self.prior,
            ema_critic=ema_critic,
        )
        self.base_rates = [[group["lr"] for group in opt.param_groups] for opt in (self.opt_g, self.opt_d)]
        self.loss = self.recipe.make_loss()
        self.penalty = self.recipe.make_critic_penalty(
            self.opt_d,
            collect_stats=True,
            output=_first_tensor_output,
        )
        self.regularizer = self.recipe.make_prior_regularizer(prior=self.prior, reference=self.prior)
        bind_formulation_records(
            self.recipe,
            self.opt_d,
            self.loss,
            self.regularizer,
            generator=self.G,
        )
        return self

    def _sample_prior(
        self,
        batch_size: int,
        generator: torch.Generator | None = None,
        noise_generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.LongTensor]:
        gen = (self.policy.latent_generator if self.policy is not None else self.latent_rng) if generator is None else generator
        ngen = (self.prior_noise_rng if self._public_components else self.noise_rng) if noise_generator is None else noise_generator
        if isinstance(self.prior, (MoGParticlePrior, ManipulatedPrior)):
            z, idx = self.prior.sample(batch_size, generator=gen, noise_generator=ngen)
        else:
            z, idx = self.prior.sample(batch_size, generator=gen)
        return z, idx

    def sample_target_given_labels(self, labels: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        rng = self.data_rng if generator is None else generator
        eps = torch.randn(len(labels), 2, generator=rng, device=rng.device).to(device=self.device, dtype=torch.float32)
        return self.centers[labels.to(device=self.device, dtype=torch.long)] + self.sigma * eps

    def sample_target(self, n: int, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        rng = self.data_rng if generator is None else generator
        labels = torch.arange(n, device=rng.device, dtype=torch.long) % self.num_classes
        perm = torch.randperm(n, generator=rng, device=rng.device)
        labels = labels[perm].to(self.device)
        x = self.sample_target_given_labels(labels, generator=rng)
        return x, labels

    def _generate_conditioned(self, z: torch.Tensor, y: torch.Tensor, *, output_sigma: float = 0.0) -> torch.Tensor:
        x = self.G(z, y)
        if getattr(self.prior, "postprocesses_generated", False):
            x = self.prior.postprocess_generated(x)
        if output_sigma > 0.0:
            gen = self.policy.noise_generator if self.policy is not None else self.noise_rng
            x = x + output_sigma * torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)
        return x

    def _step_public_components(self) -> dict:
        if self.completed_steps >= self.limit:
            raise RuntimeError("cgan_overlapping_classes execution budget exhausted")
        batch_size = self.recipe.batch_size
        base_prior = unwrap_prior(self.prior)
        eps_d_cpu = torch.randn(batch_size, 2, generator=self.data_rng, device="cpu")
        eps_g_cpu = torch.randn(batch_size, 2, generator=self.generator_data_rng, device="cpu")
        step_hash = hashlib.sha256(eps_d_cpu.numpy().tobytes() + eps_g_cpu.numpy().tobytes()).digest()
        self.batch_sequence_sha256 = hashlib.sha256(
            bytes.fromhex(self.batch_sequence_sha256) + step_hash
        ).hexdigest()
        eps_d = eps_d_cpu.to(self.device)
        eps_g = eps_g_cpu.to(self.device)

        modes = [(m, m.training) for root in (self.G, self.D) for m in root.modules()]
        try:
            with torch.autograd.set_multithreading_enabled(False):
                self.D.train()
                self.G.eval()
                with torch.no_grad():
                    z_d, idx_d = self._sample_prior(batch_size)
                    y_d = idx_d % self.num_classes
                    x_real_d = self.centers[y_d] + self.sigma * eps_d
                noise = self.policy.begin_step(x_real_d, execution_limit=self.limit)
                self.noisy_critic.std = noise.input_sigma
                with torch.no_grad():
                    x_fake_d = self._generate_conditioned(z_d, y_d, output_sigma=noise.output_sigma)
                self.policy.observe_support(z_d)
                self.policy.observe_critic_pair(x_real_d, x_fake_d)

                d_real_score, d_real_logits = self.noisy_critic(x_real_d, y_d)
                d_fake_score, d_fake_logits = self.noisy_critic(x_fake_d, y_d)
                loss_adv_d = self.loss.d_loss(d_real_score, d_fake_score)
                loss_d = loss_adv_d
                if self.recipe.conditioning == "ucd":
                    targets_d = ucd_labels(y_d, num_classes=self.num_classes, validate_args=False)
                    loss_d = loss_d + ucd_loss(
                        d_real_logits,
                        d_fake_logits,
                        targets_d,
                        weight=self.recipe.ucd_weight,
                    )
                reg_d = self.penalty(self.noisy_critic, x_real_d, x_fake_d, y_d)
                total_d = loss_d + reg_d
                self.opt_d.zero_grad(set_to_none=True)
                self.policy.before_critic_backward()
                total_d.backward()
                self.opt_d.step()
                self.policy.after_critic_step()

                with critic_g_step_mode(self.D):
                    self.G.train()
                    z_g, idx_g = self._sample_prior(batch_size)
                    y_g = idx_g % self.num_classes
                    x_fake = self._generate_conditioned(z_g, y_g, output_sigma=noise.output_sigma)
                    x_real_g = self.centers[y_g] + self.sigma * eps_g
                    self.policy.observe_sampled_rows(idx_g)
                    if hasattr(self.opt_g, "bind_origin_sample"):
                        self.opt_g.bind_origin_sample(x_fake)

                    fake_score, _ = self.noisy_critic(x_fake, y_g)
                    real_score, _ = self.noisy_critic(x_real_g, y_g)
                    loss_adv = self.loss.g_loss(fake_score, real_score)
                    prior_reg = self.recipe.prior_regularization(
                        base_prior.z,
                        regularizer=self.regularizer,
                        prior=self.prior,
                    )
                    loss_g = loss_adv + prior_reg
                    if isinstance(self.prior, ManipulatedPrior) and self.prior.has_regularizer:
                        loss_g = loss_g + self.prior.regularize(
                            base_prior.z,
                            sampled_codes=z_g,
                            indices=idx_g,
                            generated=x_fake,
                            logits=fake_score,
                        )
                    if self.transport is not None:
                        loss_g = self.transport.add(loss_g, x_fake, x_real_g)

                    self.opt_g.zero_grad(set_to_none=True)
                    self.policy.before_generator_backward()
                    protected_evaluator = None
                    if self.recipe.constraint_geometry_mode == "strict_progress":
                        width_noise = (z_g - base_prior.z[idx_g]).detach()

                        def protected_evaluator():
                            cur_z = base_prior.z[idx_g] + width_noise
                            cur_x = self._generate_conditioned(cur_z, y_g, output_sigma=0.0)
                            cur_fake, _ = self.noisy_critic(cur_x, y_g)
                            cur_real, _ = self.noisy_critic(x_real_g, y_g)
                            return (self.loss.g_loss(cur_fake, cur_real),)

                    if self.recipe.constraint_geometry_mode != "none":
                        constraint_geometry_backward(
                            loss_g,
                            self.opt_g,
                            (loss_adv,),
                            protected_evaluator=protected_evaluator,
                        )
                    else:
                        loss_g.backward()
                    self.policy.after_generator_backward(
                        loss_gan=loss_adv.detach(),
                        loss_critic=loss_adv_d.detach(),
                    )
                    self.opt_g.step()
                    self.policy.after_generator_step()
                self.policy.finish_step()
        except Exception:
            self.policy.abort_step()
            raise
        finally:
            for m, flag in modes:
                m.training = flag

        ld_v, lg_v, ladv_v, preg_v, regd_v = torch.stack(
            (loss_d, loss_g, loss_adv, prior_reg, reg_d)
        ).detach().tolist()
        self.last_losses = {
            "loss_d": float(ld_v),
            "loss_g": float(lg_v),
            "loss_adv": float(ladv_v),
            "prior_reg": float(preg_v),
            "reg_d": float(regd_v),
        }
        if not all(math.isfinite(v) for v in self.last_losses.values()):
            raise FloatingPointError("nonfinite conditional GAN update")
        return {"step": self.completed_steps, **self.last_losses}

    def step(self) -> dict:
        if self._public_components:
            return self._step_public_components()
        if self.completed_steps >= self.limit:
            raise RuntimeError("declared execution cap reached")

        if (
            self.recipe.continuous_policy is None
            and getattr(self.recipe, "lr_control", "mobility") != "stationarity"
            and self.recipe.total_steps is not None
        ):
            scale_learning_rates(
                self.completed_steps,
                self.recipe,
                [self.opt_g, self.opt_d],
                self.base_rates,
                self.prior,
            )

        batch_size = self.recipe.batch_size
        self.G.train()
        self.D.train()

        with torch.no_grad():
            z_d, idx_d = self._sample_prior(batch_size, generator=self.latent_rng, noise_generator=self.noise_rng)
            y_d = idx_d % self.num_classes
            x_fake_d = self._generate_conditioned(z_d, y_d, output_sigma=0.0)
            x_real_d = self.sample_target_given_labels(y_d, generator=self.data_rng)

        self.opt_d.zero_grad(set_to_none=True)
        d_real, d_real_logits = self.D(x_real_d, y_d)
        d_fake, d_fake_logits = self.D(x_fake_d.detach(), y_d)
        loss_d = self.loss.d_loss(d_real, d_fake)
        if self.recipe.conditioning == "ucd":
            targets_d = ucd_labels(y_d, num_classes=self.num_classes, validate_args=False)
            loss_d = loss_d + ucd_loss(
                d_real_logits,
                d_fake_logits,
                targets_d,
                weight=self.recipe.ucd_weight,
            )
        reg_d = self.penalty(self.D, x_real_d, x_fake_d.detach(), y_d)
        (loss_d + reg_d).backward()
        self.opt_d.step()

        with critic_g_step_mode(self.D):
            z_g, idx_g = self._sample_prior(batch_size, generator=self.latent_rng, noise_generator=self.noise_rng)
            y_g = idx_g % self.num_classes
            x_fake = self._generate_conditioned(z_g, y_g, output_sigma=0.0)
            x_real_g = self.sample_target_given_labels(y_g, generator=self.generator_data_rng)
            if hasattr(self.opt_g, "bind_origin_sample"):
                self.opt_g.bind_origin_sample(x_fake)

            fake_score, _ = self.D(x_fake, y_g)
            real_score, _ = self.D(x_real_g, y_g)
            loss_adv = self.loss.g_loss(fake_score, real_score)

            base_prior = unwrap_prior(self.prior)
            prior_reg = self.recipe.prior_regularization(
                base_prior.z,
                regularizer=self.regularizer,
                prior=self.prior,
            )
            loss_g = loss_adv + prior_reg
            if isinstance(self.prior, ManipulatedPrior) and self.prior.has_regularizer:
                loss_g = loss_g + self.prior.regularize(
                    base_prior.z,
                    sampled_codes=z_g,
                    indices=idx_g,
                    generated=x_fake,
                    logits=fake_score,
                )
            if self.recipe.kinetic_transport_weight:
                loss_g = loss_g + self.recipe.kinetic_transport_loss(x_fake, x_real_g)
            if self.recipe.kinetic_transport_local_weight:
                loss_g = loss_g + self.recipe.kinetic_transport_local_loss(x_fake, x_real_g)

            self.opt_g.zero_grad(set_to_none=True)
            if hasattr(self.opt_g, "set_sampled_rows") and base_prior.z.requires_grad:
                self.opt_g.set_sampled_rows(base_prior.z, idx_g)
            if self.recipe.constraint_geometry_mode != "none":
                constraint_geometry_backward(loss_g, self.opt_g, (loss_adv,))
            else:
                loss_g.backward()
            self.opt_g.step()

        self._standalone_steps += 1
        ld_v, lg_v, ladv_v, preg_v, regd_v = torch.stack(
            (loss_d, loss_g, loss_adv, prior_reg, reg_d)
        ).detach().tolist()
        self.last_losses = {
            "loss_d": float(ld_v),
            "loss_g": float(lg_v),
            "loss_adv": float(ladv_v),
            "prior_reg": float(preg_v),
            "reg_d": float(regd_v),
        }
        if not all(math.isfinite(v) for v in self.last_losses.values()):
            raise FloatingPointError("nonfinite conditional GAN update")
        return {"step": self.completed_steps, **self.last_losses}

    @torch.no_grad()
    def observe(self, n: int = 4096, seed: int | None = 10000) -> dict:
        modes = [(m, m.training) for root in (self.G, self.D) for m in root.modules()]
        try:
            self.G.eval()
            self.D.eval()
            if self._public_components and seed is None:
                eval_gen = self.eval_rng
                eval_noise_gen = self.eval_noise_rng
                target_gen = self.eval_target_rng
            else:
                eval_seed = 10000 if seed is None else int(seed)
                eval_gen = torch.Generator(device=self.device).manual_seed(eval_seed)
                eval_noise_gen = torch.Generator(device=self.device).manual_seed(eval_seed + 1)
                target_gen = torch.Generator(device="cpu").manual_seed(eval_seed + 2)

            z, idx = self._sample_prior(n, generator=eval_gen, noise_generator=eval_noise_gen)
            y = idx % self.num_classes
            samples = self._generate_conditioned(z, y, output_sigma=0.0)

            target_y = torch.arange(n, device=self.device, dtype=torch.long) % self.num_classes
            target = self.sample_target_given_labels(target_y, generator=target_gen)
            return score_cgan_overlap(
                samples,
                y,
                target=target,
                target_labels=target_y,
                centers=self.centers,
                sigma=self.sigma,
            )
        finally:
            for m, flag in modes:
                m.training = flag

    def state_dict(self) -> dict:
        if self._public_components:
            state = {
                "version": VERSION,
                "case_id": self.case_id,
                "seed": self.seed,
                "limit": self.limit,
                "recipe": self.recipe.to_dict(),
                "batch_sequence_sha256": self.batch_sequence_sha256,
                "data_rng": self.data_rng.get_state().clone(),
                "generator_data_rng": self.generator_data_rng.get_state().clone(),
                "prior_noise_rng": self.prior_noise_rng.get_state().clone(),
                "input_noise_rng": self.input_noise_generator.get_state().clone(),
                "last_losses": deepcopy(self.last_losses),
                "api_components": self.api_components,
                "api_state": self.policy.state_dict(),
                **self.recipe.prior_regularizer_checkpoint(self.regularizer),
            }
            if self.transport is not None:
                state["component_transport"] = self.transport.state_dict()
            return state
        return {
            "version": VERSION,
            "case_id": self.case_id,
            "seed": self.seed,
            "limit": self.limit,
            "completed_steps": self.completed_steps,
            "recipe": self.recipe.to_dict(),
            "generator": self.G.state_dict(),
            "critic": self.D.state_dict(),
            "prior": self.prior.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "data_rng": self.data_rng.get_state().clone(),
            "generator_data_rng": self.generator_data_rng.get_state().clone(),
            "latent_rng": self.latent_rng.get_state().clone(),
            "noise_rng": self.noise_rng.get_state().clone(),
            "batch_sequence_sha256": self.batch_sequence_sha256,
            "last_losses": deepcopy(self.last_losses),
            **self.recipe.prior_regularizer_checkpoint(self.regularizer),
        }

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict) or state.get("version") != VERSION:
            raise ValueError("incompatible historical cgan_overlap checkpoint; resume with its original source")
        if state.get("case_id") != self.case_id:
            raise ValueError("checkpoint case_id mismatch")
        if state.get("recipe") != self.recipe.to_dict():
            raise ValueError("checkpoint recipe mismatch")
        if self._public_components:
            if "batch_sequence_sha256" not in state or "api_state" not in state:
                raise ValueError("incomplete public_components cgan_overlap checkpoint")
            self.recipe.restore_prior_regularizer(
                self.regularizer, state.get("prior_regularizer"), validate_only=True
            )
            if self.transport is None:
                if state.get("component_transport") is not None:
                    raise ValueError("inactive cgan_overlap fixture cannot restore active transport")
            else:
                if state.get("component_transport") is None:
                    raise ValueError("active cgan_overlap fixture is missing transport checkpoint")
                self.transport.load_state_dict(state["component_transport"])
            self.policy.load_state_dict(state["api_state"])
            self.recipe.restore_prior_regularizer(self.regularizer, state.get("prior_regularizer"))
            self.batch_sequence_sha256 = str(state["batch_sequence_sha256"])
            self.last_losses = deepcopy(state["last_losses"])
            self.data_rng.set_state(state["data_rng"].detach().to(device="cpu", dtype=torch.uint8).clone())
            self.generator_data_rng.set_state(
                state["generator_data_rng"].detach().to(device="cpu", dtype=torch.uint8).clone()
            )
            self.prior_noise_rng.set_state(
                state["prior_noise_rng"].detach().to(device="cpu", dtype=torch.uint8).clone()
            )
            self.input_noise_generator.set_state(
                state["input_noise_rng"].detach().to(device="cpu", dtype=torch.uint8).clone()
            )
            return

        self._standalone_steps = int(state["completed_steps"])
        self.G.load_state_dict(state["generator"])
        self.D.load_state_dict(state["critic"])
        self.prior.load_state_dict(state["prior"])
        self.opt_g.load_state_dict(state["opt_g"])
        self.opt_d.load_state_dict(state["opt_d"])
        self.data_rng.set_state(state["data_rng"].detach().to(device="cpu", dtype=torch.uint8).clone())
        self.generator_data_rng.set_state(
            state["generator_data_rng"].detach().to(device="cpu", dtype=torch.uint8).clone()
        )
        self.latent_rng.set_state(state["latent_rng"].detach().to(device="cpu", dtype=torch.uint8).clone())
        self.noise_rng.set_state(state["noise_rng"].detach().to(device="cpu", dtype=torch.uint8).clone())
        self.batch_sequence_sha256 = state.get("batch_sequence_sha256", self.batch_sequence_sha256)
        self.last_losses = deepcopy(state["last_losses"])
        self.recipe.restore_prior_regularizer(self.regularizer, state.get("prior_regularizer"))


def build_case(
    case_id: str = CASE_ID,
    *,
    device: str | torch.device = "cpu",
    seed: int = DEFAULT_SEED,
    recipe_name: str | None = "bispf",
    max_steps: int | None = None,
    recipe: Recipe | str | None = None,
    prior: nn.Module | None = None,
    components: Any = None,
) -> CGANOverlapFixture:
    if case_id != CASE_ID:
        raise ValueError(f"unknown cgan overlap case: {case_id!r}")
    return CGANOverlapFixture(
        _CASES[0],
        recipe_name=recipe_name,
        recipe=recipe,
        prior=prior,
        device=device,
        seed=seed,
        max_steps=max_steps,
        components=components,
    )
