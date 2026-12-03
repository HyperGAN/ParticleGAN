"""Public-API Aligned Laws v3 dynamical toy probe decoupling deep-critic conditioning.

Implements ``fl_law4_cond_swap_deep_critic_v3``, resolving Cross-Law Leak 2 in
``fl_law4_cond_swap_deep_critic_v2`` while leaving ``api_aligned_laws_45.py`` and
all historical ``v2`` receipts byte-for-byte untouched:

- **Main arm (Arm A):** Unmodified ``GANTrainer`` with shallow 3L G + deep 16L
  skip-free LeakyReLU D (``fourier=0``) on the 8-mode 2D Gaussian ring
  (``R=2.5, sigma=0.08``), gating ``modes == 8``, ``hq >= 0.90``,
  ``mass_tv <= 0.12``, and ``valley_fraction <= 0.05``.
- **Standalone critic-only arm (Arm B, ``paired_arm_scope`` active role =
  ``["discriminator"]``):** Trains an identical 16L skip-free critic strictly via
  the recipe's public ``make_optimizers``, ``make_loss``, ``make_critic_penalty``,
  and ``UpdatePolicy`` (zero generator or prior optimizer steps) against fixed
  8-mode ring positives and explicit 50% on-ring + 50% angular-valley-midpoint
  negatives, gating live held-out ``valley_arm_critic_auc >= 0.85`` over the
  terminal sustained window.

Because Arm B presents persistent same-radius angular-valley negatives, Law 1
generator pullback cannot starve the critic of valley negatives, nor does the
Bayes-optimal critic decay to a constant at equilibrium. Unconditioned or
damaged 16L critics fail Arm B even when Arm A's generator succeeds.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from typing import Any

import numpy as np
import torch

from lib.toy_models import SimpleMLPDiscriminator, SimpleMLPGenerator
from particlegan import (
    InputNoise,
    Recipe,
    UpdatePolicy,
    bind_formulation_records,
    init,
)

from . import api_aligned_laws_45 as al45
from .reproducibility import DEFAULT_SEED, construction_rng

VERSION = "aligned-laws-v3-probes-v1"

TASKS: tuple[str, ...] = ("fl_law4_cond_swap_deep_critic_v3",)

_NO_EMA_FORMULATIONS = al45._NO_EMA_FORMULATIONS | frozenset({"unified_v16"})

_EXACT_CEILING_METRICS = frozenset({
    "finite_fraction",
})

_RING8_MODES: int = al45._RING8_MODES
_RING8_RADIUS: float = al45._RING8_RADIUS
_RING8_SIGMA: float = al45._RING8_SIGMA


def _seed_int(tag: str, seed: int) -> int:
    digest = hashlib.sha256(f"api_aligned_laws_v3:{int(seed)}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


# ---------------------------------------------------------------------------
# Frozen Specifications & Strictly Problem-Only Thresholds
# ---------------------------------------------------------------------------

THRESHOLDS: dict[str, list[list[Any]]] = {
    "fl_law4_cond_swap_deep_critic_v3": [
        ["finite_fraction", "==", 1.0],
        ["modes", "==", 8],
        ["hq", ">=", 0.90],
        ["mass_tv", "<=", 0.12],
        ["valley_fraction", "<=", 0.05],
        ["valley_arm_critic_auc", ">=", 0.85],
    ],
}

SPECS: dict[str, dict[str, Any]] = {
    "fl_law4_cond_swap_deep_critic_v3": {
        "task_id": "fl_law4_cond_swap_deep_critic_v3",
        "case_id": "fl_law4_cond_swap_deep_critic_v3",
        "kind": "fl_law4_cond_swap_deep_critic_v3",
        "law": "law4_cond",
        "capability": "recover_deep_spectral_conditioning",
        "title": "Law 4.2 (v3): Shallow 3L G + Deep 16L Critic with Paired Standalone Valley Critic Arm",
        "goal": (
            "Learn an 8-mode 2D ring with a 3L G + 16L skip-free critic (8/8 modes, hq >= 0.90, "
            "mass_tv <= 0.12, valley_fraction <= 0.05) while independently proving the identical "
            "16L skip-free critic architecture separates ring modes from same-radius angular-valley "
            "negatives on a paired critic-only arm (valley_arm_critic_auc >= 0.85), decoupling "
            "deep-critic conditioning from fast Law-1 generator convergence."
        ),
        "target": (
            "Paired two-arm 8-mode 2D Gaussian ring (R=2.5, sigma=0.08): Arm A 3L G + 16L skip-free "
            "LeakyReLU D (fourier=0); Arm B standalone 16L skip-free D (zero G/prior updates) on "
            "ring positives vs 50% on-ring + 50% angular-valley-midpoint negatives."
        ),
        "execution_path": "public_trainer",
        "paired_arm_scope": "public_trainer_with_deep_critic_valley_arm",
        "resources": {"num_particles": 256, "z_dim": 4, "batch_size": 256},
        "prior": {"kind": "mog", "sigma": 0.08, "standardize": False},
        "model": {
            "generator_family": "simple_mlp",
            "g_hidden": 64,
            "g_layers": 3,
            "out_dim": 2,
            "discriminator_family": "deep_skipfree_mlp",
            "d_hidden": 64,
            "d_layers": 16,
            "fourier": 0,
            "paired_valley_critic_layers": 16,
        },
        "steps": 800,
        "eval_samples": 4096,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
}

HOST_DEFINITIONS: dict[str, dict[str, Any]] = SPECS


def list_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for tid in TASKS:
        spec = SPECS[tid]
        rows.append({
            "id": tid,
            "title": spec["title"],
            "goal": spec["goal"],
            "kind": spec["view_kind"],
            "scope": (
                f"Aligned Laws v3 ({spec['law']} / {spec['capability']}; "
                f"{spec['paired_arm_scope']}) public-API dynamical probe."
            ),
            "legacy_ids": ["aligned-laws-fl_law4_cond_swap_deep_critic_v2"],
            "default_steps": int(spec["steps"]),
            "batch_size": int(spec["resources"]["batch_size"]),
            "eval_samples": int(spec["eval_samples"]),
            "evaluation_observations": int(spec["observations"]),
            "terminal_observations": int(spec["minimum_stable_checks"]),
            "thresholds": deepcopy(THRESHOLDS[tid]),
            "sampling": spec["sampling_law"],
            "default_recipe": "axiom",
            "protocol_seed": DEFAULT_SEED,
            "checkpoint_required": True,
            "checkpoint_capabilities": {"exact_continuation": True},
        })
    return rows


# ---------------------------------------------------------------------------
# Target Samplers (Isolated Generator Streams Only)
# ---------------------------------------------------------------------------

def sample_ring8_target(n: int, rng: torch.Generator) -> torch.Tensor:
    return al45.sample_ring8_target(n, rng)


def sample_ring8_valley_mixture(n: int, rng: torch.Generator) -> torch.Tensor:
    """Fixed 50% on-ring + 50% same-radius angular-valley-midpoint negatives."""
    n_int = int(n)
    n_core = n_int // 2
    n_val = n_int - n_core
    centers, valleys = al45._ring8_centers_and_valleys()
    c_idx = torch.randint(0, _RING8_MODES, (n_core,), generator=rng)
    v_idx = torch.randint(0, _RING8_MODES, (n_val,), generator=rng)
    x_core = centers[c_idx] + _RING8_SIGMA * torch.randn((n_core, 2), generator=rng)
    x_val = valleys[v_idx] + _RING8_SIGMA * torch.randn((n_val, 2), generator=rng)
    return torch.cat((x_core, x_val), dim=0)


# ---------------------------------------------------------------------------
# Signed-Margin Scoring Helpers (Fail-Closed on NaN / Inf)
# ---------------------------------------------------------------------------

def _is_exact_guard(name: str, op: str, bound: float) -> bool:
    return op == "==" or (op == ">=" and bound == 1.0 and name in _EXACT_CEILING_METRICS)


def _finalize_observation(
    task_id: str,
    raw_metrics: dict[str, Any],
    views: list[dict[str, Any]],
) -> dict[str, Any]:
    thresholds = THRESHOLDS[task_id]
    metrics: dict[str, float | int] = {}
    for k, v in raw_metrics.items():
        if v is None or isinstance(v, bool):
            metrics[k] = float("nan")
        elif isinstance(v, int):
            metrics[k] = int(v)
        else:
            metrics[k] = float(v)

    margins: dict[str, float] = {}
    continuous_margins: list[float] = []
    failed: list[str] = []

    for name, op, bound in thresholds:
        b = float(bound)
        scale = max(abs(b), 1e-6) if b != 0.0 else 1.0
        val = float(metrics.get(name, float("nan")))
        if not math.isfinite(val):
            margin = -10.0
            ok = False
            metrics[name] = (b + 10.0 * scale) if op == "<=" else (b - 10.0 * scale)
        else:
            if op == ">=":
                ok = val >= b
                margin = (val - b) / scale
            elif op == "<=":
                ok = val <= b
                margin = (b - val) / scale
            elif op == "==":
                ok = val == b
                margin = 0.0 if ok else -abs(val - b) / scale
            else:
                ok = False
                margin = -10.0
        if not math.isfinite(margin):
            margin = -10.0
            ok = False
        margins[name] = float(margin)
        if not _is_exact_guard(str(name), str(op), b):
            continuous_margins.append(float(margin))
        if not ok:
            failed.append(f"{name} {op} {bound}")

    for k, v in list(metrics.items()):
        if isinstance(v, float) and not math.isfinite(v):
            metrics[k] = 0.0

    worst_all = min(margins.values()) if margins else -10.0
    min_margin = float(worst_all) if worst_all < 0.0 else (
        float(min(continuous_margins)) if continuous_margins else float(worst_all)
    )
    metrics["min_margin"] = min_margin
    return {
        "metrics": metrics,
        "margins": margins,
        "min_margin": min_margin,
        "passed": len(failed) == 0,
        "failed_bounds": sorted(set(failed)),
        "views": views,
    }


def _fallback_scatter(title: str, ref: torch.Tensor, lim: float = 3.5) -> list[dict[str, Any]]:
    return [{
        "kind": "scatter",
        "title": title,
        "target": ref[:512].detach().cpu(),
        "samples": torch.zeros((4, 2), dtype=torch.float32),
        "xlim": [-lim, lim],
        "ylim": [-lim, lim],
        "aspect": "equal",
        "caption": "Nonfinite output fallback.",
    }]


@torch.no_grad()
def score_fl_law4_cond_swap_deep_critic_v3(
    samples: torch.Tensor,
    *,
    valley_arm_critic_auc: float = 0.0,
    valley_arm_auc_history: list[float] | None = None,
    main_arm_critic_valley_auc: float = 0.5,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "fl_law4_cond_swap_deep_critic_v3"
    centers, valleys = al45._ring8_centers_and_valleys()
    ref = (
        sample_ring8_target(1024, torch.Generator().manual_seed(43001))
        if reference is None
        else reference.detach().cpu().float()
    )
    pts = samples.detach().cpu().float()
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0 or not torch.isfinite(pts).all():
        ff = float(torch.isfinite(pts).all(dim=-1).float().mean().item()) if pts.ndim == 2 and len(pts) else 0.0
        return _finalize_observation(
            task_id,
            {
                "finite_fraction": ff,
                "modes": 0,
                "hq": 0.0,
                "mass_tv": 1.0,
                "valley_fraction": 1.0,
                "valley_arm_critic_auc": 0.0,
                "main_arm_critic_valley_auc": 0.0,
            },
            _fallback_scatter("Law 4.2 (v3): 8-mode ring (3L G + 16L D)", ref),
        )

    d_c = torch.cdist(pts, centers)
    min_dc, idx = d_c.min(dim=1)
    hq_mask = min_dc <= (3.5 * _RING8_SIGMA)
    hq = float(hq_mask.float().mean().item())
    counts = torch.bincount(idx[hq_mask], minlength=_RING8_MODES)
    min_cnt = max(4, len(pts) // (_RING8_MODES * 4))
    modes = int((counts >= min_cnt).sum().item())
    emp_w = torch.bincount(idx, minlength=_RING8_MODES).float() / float(len(pts))
    mass_tv = float(0.5 * (emp_w - (1.0 / float(_RING8_MODES))).abs().sum().item())
    d_v = torch.cdist(pts, valleys).min(dim=1).values
    valley_fraction = float((d_v <= 0.45).float().mean().item())
    auc_arm = float(valley_arm_critic_auc) if math.isfinite(float(valley_arm_critic_auc)) else 0.0
    auc_main = float(main_arm_critic_valley_auc) if math.isfinite(float(main_arm_critic_valley_auc)) else 0.0

    metrics = {
        "finite_fraction": 1.0,
        "modes": modes,
        "hq": hq,
        "mass_tv": mass_tv,
        "valley_fraction": valley_fraction,
        "valley_arm_critic_auc": auc_arm,
        "main_arm_critic_valley_auc": auc_main,
    }

    hist_vals = list(valley_arm_auc_history) if valley_arm_auc_history else [0.5, auc_arm]
    if len(hist_vals) < 2:
        hist_vals = [0.5, hist_vals[0]]
    xs = np.linspace(0.0, 1.0, len(hist_vals), dtype=np.float32)
    target_line = np.stack((xs, np.full_like(xs, 0.85)), axis=1)
    sample_line = np.stack((xs, np.clip(np.asarray(hist_vals, dtype=np.float32), 0.0, 1.0)), axis=1)

    views = [
        {
            "kind": "scatter",
            "title": "Arm A: 8-mode ring (3L G + 16L D)",
            "target": ref[:512],
            "samples": pts[:512].clamp(-4.0, 4.0),
            "xlim": [-3.5, 3.5],
            "ylim": [-3.5, 3.5],
            "aspect": "equal",
            "xlabel": "x1",
            "ylabel": "x2",
            "caption": (
                f"modes={modes}/8, hq={hq:.3f} (>=0.90), tv={mass_tv:.3f}, "
                f"valley={valley_fraction:.3f}."
            ),
        },
        {
            "kind": "line",
            "title": "Arm B: Standalone 16L critic core-vs-valley ROC-AUC",
            "target": target_line,
            "samples": sample_line,
            "xlim": [0.0, 1.0],
            "ylim": [0.4, 1.05],
            "xlabel": "progress",
            "ylabel": "ROC-AUC (cores > valleys)",
            "caption": f"valley_arm_critic_auc={auc_arm:.3f} (gate >= 0.85).",
        },
    ]
    return _finalize_observation(task_id, metrics, views)


# ---------------------------------------------------------------------------
# Oracle PASS + Destructive Negative Controls (Forked RNG, Pure CPU)
# ---------------------------------------------------------------------------

def oracle_controls() -> dict[str, dict[str, Any]]:
    """Verify v3 scorer passes genuine targets and fails destructive controls."""
    with torch.random.fork_rng(devices=[]):
        rng = torch.Generator(device="cpu").manual_seed(945301)
        out: dict[str, dict[str, Any]] = {}

        def _rec(name: str, obs: dict[str, Any], expected: bool) -> None:
            out[name] = {
                "expected_pass": bool(expected),
                "passed": bool(obs["passed"]),
                "min_margin": float(obs["min_margin"]),
                "failed_bounds": list(obs["failed_bounds"]),
            }

        ora_r8 = sample_ring8_target(4096, rng)
        _rec(
            "fl_law4_swap_v3_oracle_pass",
            score_fl_law4_cond_swap_deep_critic_v3(
                ora_r8,
                valley_arm_critic_auc=0.98,
                valley_arm_auc_history=[0.50, 0.88, 0.98],
                main_arm_critic_valley_auc=0.68,
                reference=ora_r8,
            ),
            True,
        )
        # Destructive control A: Oracle G + dead/unconditioned 16L critic (AUC = 0.50) MUST FAIL!
        _rec(
            "fl_law4_swap_v3_dead_critic_fail",
            score_fl_law4_cond_swap_deep_critic_v3(
                ora_r8,
                valley_arm_critic_auc=0.50,
                valley_arm_auc_history=[0.50, 0.50],
                reference=ora_r8,
            ),
            False,
        )
        # Destructive control B: Oracle G + unstable unconditioned 16L critic (AUC = 0.81 < 0.85) MUST FAIL!
        _rec(
            "fl_law4_swap_v3_unstable_critic_fail",
            score_fl_law4_cond_swap_deep_critic_v3(
                ora_r8,
                valley_arm_critic_auc=0.81,
                valley_arm_auc_history=[0.50, 0.72, 0.81],
                reference=ora_r8,
            ),
            False,
        )
        # Destructive control C: Collapsed G + healthy critic MUST FAIL!
        _rec(
            "fl_law4_swap_v3_collapsed_g_fail",
            score_fl_law4_cond_swap_deep_critic_v3(
                torch.zeros_like(ora_r8),
                valley_arm_critic_auc=0.98,
                reference=ora_r8,
            ),
            False,
        )
        # Destructive control D: Generator with 50% valley ghost mass + healthy critic MUST FAIL!
        valley_spill = sample_ring8_valley_mixture(4096, rng)
        _rec(
            "fl_law4_swap_v3_valley_spill_fail",
            score_fl_law4_cond_swap_deep_critic_v3(
                valley_spill,
                valley_arm_critic_auc=0.98,
                reference=ora_r8,
            ),
            False,
        )
        return out


# ---------------------------------------------------------------------------
# Standalone 16L Critic-Only Valley Arm
# ---------------------------------------------------------------------------

class _DeepCriticValleyArm:
    """Synchronous critic-only arm training the exact 16L skip-free D on ring vs valley negatives."""

    def __init__(
        self,
        *,
        recipe: Recipe,
        device: torch.device,
        seed: int,
        limit: int,
        components: Any = None,
    ) -> None:
        self.recipe = recipe
        self.device = device
        self.limit = int(limit)

        # Tiny dummy generator & prior so recipe.make_optimizers executes identically; never stepped.
        self.G = SimpleMLPGenerator(z_dim=4, hidden_dim=16, n_hidden=1, out_dim=2).to(device)
        self.D = SimpleMLPDiscriminator(in_dim=2, hidden_dim=64, n_hidden=16, fourier=0).to(device)
        if components is not None:
            components.initialize(self.G, component="deep_valley_critic_generator")
            components.initialize(self.D, component="deep_valley_critic_discriminator")
        else:
            init.deterministic_orthogonal_(self.G, seed=_seed_int("deep_valley_critic:G", seed))
            init.deterministic_orthogonal_(self.D, seed=_seed_int("deep_valley_critic:D", seed))

        self.prior = al45._make_prior_for_spec(
            recipe,
            SPECS["fl_law4_cond_swap_deep_critic_v3"]["prior"],
            device=device,
            seed=seed,
            tag="deep_valley_critic",
            components=components,
            aux_name="deep_valley_critic",
        )
        ema_critic = (
            None
            if recipe.effective_critic_formulation in _NO_EMA_FORMULATIONS
            else deepcopy(self.D)
        )
        self.opt_g, self.opt_d = recipe.make_optimizers(
            self.G, self.D, self.prior, ema_critic=ema_critic
        )
        self.loss = recipe.make_loss()
        self.regularizer = recipe.make_prior_regularizer(prior=self.prior, reference=self.prior)
        self.penalty = recipe.make_critic_penalty(self.opt_d, collect_stats=True)
        bind_formulation_records(recipe, self.opt_d, self.loss, self.regularizer, generator=self.G)

        def _stream(family: str, comp: str, purpose: str) -> torch.Generator:
            if components is not None:
                return components.streams.generator(
                    family, component=f"deep_valley_critic_{comp}", purpose=purpose
                )
            return torch.Generator(device=device).manual_seed(
                _seed_int(f"deep_valley_critic:{family}:{comp}:{purpose}", seed)
            )

        self.policy = UpdatePolicy(
            recipe,
            self.G,
            self.D,
            prior=self.prior,
            generator_optimizer=self.opt_g,
            critic_optimizer=self.opt_d,
            seed=seed,
            penalty=self.penalty,
            streams={
                "latent_generator": _stream("prior", "latent", "indices"),
                "penalty_generator": _stream("noise", "penalty", "training"),
                "eval_generator": _stream("eval", "sampler", "samples"),
                "noise_generator": _stream("noise", "generator", "output"),
            },
        )
        if recipe.effective_critic_formulation in _NO_EMA_FORMULATIONS and hasattr(self.policy, "ema_critic"):
            self.policy.ema_critic = None
        self.input_noise_rng = _stream("noise", "critic", "input")
        self.noisy_critic = InputNoise(self.D, generator=self.input_noise_rng)
        self.noisy_critic.std = float(recipe.input_noise_std)

    def step(self, x_real: torch.Tensor, x_fake: torch.Tensor) -> dict[str, Any]:
        with torch.autograd.set_multithreading_enabled(False):
            self.D.train()
            self.policy.begin_step(x_real, execution_limit=self.limit)
            self.noisy_critic.std = float(self.recipe.input_noise_std)
            self.policy.observe_critic_pair(x_real, x_fake)
            loss_adv_d = self.loss.d_loss(self.noisy_critic(x_real), self.noisy_critic(x_fake))
            reg_d = self.penalty(self.noisy_critic, x_real, x_fake)
            total_d = loss_adv_d + reg_d
            self.opt_d.zero_grad(set_to_none=True)
            self.policy.before_critic_backward()
            total_d.backward()
            self.opt_d.step()
            self.policy.after_critic_step()
            # Standalone critic-only arm: complete policy lifecycle without mutating G or prior.
            self.policy.before_generator_backward()
            self.policy.after_generator_backward(
                loss_gan=loss_adv_d.detach(),
                loss_critic=loss_adv_d.detach(),
            )
            self.policy.after_generator_step()
            self.policy.finish_step()
        return {
            "valley_arm_loss_d": float(loss_adv_d.detach().item()),
            "valley_arm_reg_d": float(reg_d.detach().item()),
            "penalty_stats": getattr(self.penalty, "last_stats", None),
        }

    def eval_valley_auc(self, eval_seed: int) -> float:
        centers, valleys = al45._ring8_centers_and_valleys()
        auc_rng = torch.Generator(device="cpu").manual_seed(_seed_int("valley_arm:auc", eval_seed))
        c_idx = torch.randint(0, _RING8_MODES, (256,), generator=auc_rng)
        v_idx = torch.randint(0, _RING8_MODES, (256,), generator=auc_rng)
        x_core = (centers[c_idx] + _RING8_SIGMA * torch.randn((256, 2), generator=auc_rng)).to(self.device)
        x_val = (valleys[v_idx] + _RING8_SIGMA * torch.randn((256, 2), generator=auc_rng)).to(self.device)
        was_tr = self.D.training
        self.D.eval()
        try:
            with torch.no_grad():
                s_core = self.D(x_core)
                s_val = self.D(x_val)
        finally:
            self.D.train(was_tr)
        return al45._roc_auc_pos_gt_neg(s_core, s_val)

    def state_dict(self) -> dict[str, Any]:
        return {
            "G": self.G.state_dict(),
            "D": self.D.state_dict(),
            "prior": self.prior.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "policy": self.policy.state_dict(),
            "input_noise_rng": self.input_noise_rng.get_state().clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.G.load_state_dict(state["G"])
        self.D.load_state_dict(state["D"])
        self.prior.load_state_dict(state["prior"])
        self.opt_g.load_state_dict(state["opt_g"])
        self.opt_d.load_state_dict(state["opt_d"])
        self.policy.load_state_dict(state["policy"])
        self.input_noise_rng.set_state(state["input_noise_rng"].clone())


# ---------------------------------------------------------------------------
# Main Public-API Fixture
# ---------------------------------------------------------------------------

class AlignedLawsV3Fixture:
    """Public-API GANTrainer + standalone 16L critic-only arm fixture for Aligned Laws v3."""

    def __init__(
        self,
        task_id: str,
        *,
        device: str | torch.device = "cpu",
        seed: int = DEFAULT_SEED,
        recipe_name: str = "axiom",
        max_steps: int | None = None,
        recipe_overrides: dict[str, Any] | None = None,
        components: Any = None,
    ) -> None:
        if task_id not in SPECS:
            raise ValueError(f"unsupported aligned_laws_v3 task: {task_id!r}")
        self.task_id = task_id
        self.spec = deepcopy(SPECS[task_id])
        self.device = torch.device(device)
        self.seed = int(seed)
        self.limit = int(self.spec["steps"] if max_steps is None else max_steps)
        self.recipe = (
            components.recipe
            if components is not None
            else al45._resolve_recipe(self.spec, recipe_name, recipe_overrides, self.limit)
        )
        self.aux_trainers: dict[str, Any] = {}
        self.aux_components: dict[str, Any] = {}
        self.api_components = [
            "particlegan.Recipe",
            "particlegan.init.deterministic_orthogonal_",
            "particlegan.GANTrainer",
            "particlegan.UpdatePolicy",
        ]

        with construction_rng(self.seed, self.device):
            g = SimpleMLPGenerator(z_dim=4, hidden_dim=64, n_hidden=3, out_dim=2).to(self.device)
            d = SimpleMLPDiscriminator(in_dim=2, hidden_dim=64, n_hidden=16, fourier=0).to(self.device)
            self.trainer = al45._make_trainer_for_arm(
                self.recipe,
                g,
                d,
                self.spec["prior"],
                device=self.device,
                seed=self.seed,
                limit=self.limit,
                tag=task_id,
                components=components,
            )
            self.valley_arm = _DeepCriticValleyArm(
                recipe=self.recipe,
                device=self.device,
                seed=self.seed,
                limit=self.limit,
                components=components,
            )
            self.aux_components["deep_valley_critic"] = self.valley_arm

        def _data_stream(name: str) -> torch.Generator:
            if components is not None:
                return components.streams.generator("data", component=name, purpose="training", device="cpu")
            return torch.Generator(device="cpu").manual_seed(_seed_int(f"{task_id}:data:{name}", self.seed))

        self.data_rng = _data_stream("target")
        self.valley_pos_rng = _data_stream("valley_arm_pos")
        self.valley_neg_rng = _data_stream("valley_arm_neg")
        self._batch_sequence_sha256 = hashlib.sha256(f"{VERSION}:{task_id}".encode("utf-8")).hexdigest()
        self._valley_auc_history: list[float] = [self.valley_arm.eval_valley_auc(self.seed + 10000)]

    @property
    def completed_steps(self) -> int:
        return int(self.trainer.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def _hash_batch(self, *tensors: torch.Tensor) -> None:
        h = hashlib.sha256(bytes.fromhex(self._batch_sequence_sha256))
        for tensor in tensors:
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        self._batch_sequence_sha256 = h.hexdigest()

    def _eval_main_critic_auc(self, eval_seed: int) -> float:
        centers, valleys = al45._ring8_centers_and_valleys()
        auc_rng = torch.Generator(device="cpu").manual_seed(_seed_int("main_arm:auc", eval_seed))
        c_idx = torch.randint(0, _RING8_MODES, (256,), generator=auc_rng)
        v_idx = torch.randint(0, _RING8_MODES, (256,), generator=auc_rng)
        x_core = (centers[c_idx] + _RING8_SIGMA * torch.randn((256, 2), generator=auc_rng)).to(self.device)
        x_val = (valleys[v_idx] + _RING8_SIGMA * torch.randn((256, 2), generator=auc_rng)).to(self.device)
        was_tr = self.trainer.D.training
        self.trainer.D.eval()
        try:
            with torch.no_grad():
                s_core = self.trainer.D(x_core)
                s_val = self.trainer.D(x_val)
        finally:
            self.trainer.D.train(was_tr)
        return al45._roc_auc_pos_gt_neg(s_core, s_val)

    def step(self) -> dict[str, Any]:
        bs = int(self.recipe.batch_size)
        real_main = sample_ring8_target(bs, self.data_rng)
        real_arm = sample_ring8_target(bs, self.valley_pos_rng)
        fake_arm = sample_ring8_valley_mixture(bs, self.valley_neg_rng)
        self._hash_batch(real_main, real_arm, fake_arm)

        out_main = self.trainer.step(real_main.to(self.device))
        out_arm = self.valley_arm.step(real_arm.to(self.device), fake_arm.to(self.device))

        step_n = int(self.trainer.completed_steps)
        cadence = max(1, self.limit // max(1, int(self.spec["observations"])))
        if step_n % cadence == 0 or step_n == self.limit:
            self._valley_auc_history.append(self.valley_arm.eval_valley_auc(self.seed + 10000))

        return {
            **out_main,
            "valley_arm_loss_d": out_arm["valley_arm_loss_d"],
            "valley_arm_reg_d": out_arm["valley_arm_reg_d"],
        }

    def observe(self, *, n: int | None = None, seed: int | None = None) -> dict[str, Any]:
        eval_n = int(self.spec["eval_samples"] if n is None else n)
        eval_seed = self.seed + 10000 if seed is None else int(seed)
        ev_gen = torch.Generator(device=self.device).manual_seed(_seed_int(f"{self.task_id}:eval:z", eval_seed))
        ref_gen = torch.Generator(device="cpu").manual_seed(_seed_int(f"{self.task_id}:eval:ref", eval_seed))
        with torch.no_grad():
            samples = self.trainer.sample(eval_n, output_noise=False, generator=ev_gen)
        ref = sample_ring8_target(min(eval_n, 1024), ref_gen)
        arm_auc = self.valley_arm.eval_valley_auc(eval_seed)
        main_auc = self._eval_main_critic_auc(eval_seed)
        return score_fl_law4_cond_swap_deep_critic_v3(
            samples,
            valley_arm_critic_auc=arm_auc,
            valley_arm_auc_history=self._valley_auc_history,
            main_arm_critic_valley_auc=main_auc,
            reference=ref,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "version": VERSION,
            "task_id": self.task_id,
            "seed": self.seed,
            "recipe_signature": self.recipe.to_dict(),
            "trainer": self.trainer.state_dict(),
            "valley_arm": self.valley_arm.state_dict(),
            "data_rng": self.data_rng.get_state().clone(),
            "valley_pos_rng": self.valley_pos_rng.get_state().clone(),
            "valley_neg_rng": self.valley_neg_rng.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
            "valley_auc_history": list(self._valley_auc_history),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("schema_version") != 1
            or state.get("version") != VERSION
            or state.get("task_id") != self.task_id
        ):
            raise ValueError(f"incompatible aligned_laws_v3 checkpoint for {self.task_id!r}")
        if state.get("recipe_signature") != self.recipe.to_dict():
            raise ValueError("aligned_laws_v3 checkpoint recipe mismatch")
        self.seed = int(state["seed"])
        self.trainer.load_state_dict(state["trainer"])
        self.valley_arm.load_state_dict(state["valley_arm"])
        self.data_rng.set_state(state["data_rng"].clone())
        self.valley_pos_rng.set_state(state["valley_pos_rng"].clone())
        self.valley_neg_rng.set_state(state["valley_neg_rng"].clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])
        self._valley_auc_history = [float(v) for v in state.get("valley_auc_history", [0.5])]


def build_case(
    case_id: str,
    *,
    device: str | torch.device = "cpu",
    seed: int = DEFAULT_SEED,
    recipe_name: str = "axiom",
    max_steps: int | None = None,
    recipe_overrides: dict[str, Any] | None = None,
    components: Any = None,
) -> AlignedLawsV3Fixture:
    return AlignedLawsV3Fixture(
        case_id,
        device=device,
        seed=seed,
        recipe_name=recipe_name,
        max_steps=max_steps,
        recipe_overrides=recipe_overrides,
        components=components,
    )
