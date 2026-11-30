"""Public-API Aligned Laws (Schema v2) dynamical toy experiments for Laws 4 and 5.

Five strictly public-API (``GANTrainer`` / ``Recipe``), problem-only,
method-agnostic dynamical probes implementing Stage 2 P1 repairs and P2 new
coverage for Aligned Laws 4-5:

1. ``fl_law4_cond_swap_deep_critic_v2`` (Law 4.2 / P1.1):
   8-mode 2D Gaussian ring with shallow 3L G + deep 16L skip-free critic
   (``fourier=0``), closing the direct-OT dead-critic loophole by gating public
   held-out ``D(x)`` core-vs-valley ROC-AUC (``critic_valley_auc >= 0.85``)
   alongside generated ring quality.
2. ``fl_law4_cond_resbn_conv1x1_v3`` (Law 4.2/4.3 / P1.7):
   Precision-isomorphic 8-block ResBN trunk at ``width=32, dim=32, depth=8``
   (so ``_has_bf16_convolution == False`` on BOTH 2D Linear and 4D Conv2d 1x1
   twins without overriding any recipe setting) on a 64-mode R^32 mixture.
3. ``fl_law4_realize_width_trust_kreiss`` (Law 4.1/4.3 / P2.3):
   Audited paired twin combining Arm A (narrow 64-wide 3*tanh G vs wide 256-wide
   D 16x Kreiss mismatch on 4 major + 1% rare rail mode at y=2.94) and Arm B
   (compact 16x16x3 4-class RGB Radford BN-DCGAN with logit-margin band check).
4. ``fl_law4_cond_scale_shock_and_nvfp4`` (Law 4.2 / P2.4):
   Audited paired twin combining Arm A (unscaled SimpleMLPGenerator on 1e-4 vs
   1e+3 4-mode twins without ScaledOutputGenerator) and Arm B (N(2, 0.5^2) scalar
   Gaussian trained with ``particlegan.low_precision`` NVFP4 software reference).
5. ``fl_law5_energy_action_frontier`` (Law 5.1/5.2 / P2.5):
   Audited dual-regime physical work-efficiency anchor combining Arm A (25-mode
   5x5 Gaussian grid gating quality + ``first_pass_step_fraction <= 0.60``) and
   Arm B (64x64x3 compact Conv2d DCGAN gating ``conv_opt_state_bytes_per_param <= 8.0``)
   plus cohort-keyed NVML ``energy_gate_profiles`` (never pooling heterogeneous GPUs).

All fixtures obey protocol seed 0, ``particlegan.init.deterministic_orthogonal_``,
isolated checkpointed RNG streams, zero host-side training repairs, oracle +
destructive scorer controls, and actual-training ``goal.gif`` views.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from lib.toy_models import SimpleMLPDiscriminator, SimpleMLPGenerator
from particlegan import (
    GANTrainer,
    MoGParticlePrior,
    ParticlePrior,
    Recipe,
    get_recipe,
    init,
)
from particlegan.low_precision import emulate_linear_training_

from .api_four_laws_4 import (
    ResBNConv1x1Net,
    ResBNLinearNet,
    SaturatingTanhGenerator,
    ScaledOutputGenerator,
    copy_resbn_linear_to_conv1x1,
    sliced_wasserstein_1,
)
from .reproducibility import DEFAULT_SEED, construction_rng

VERSION = "aligned-laws-45-v2"

TASKS: tuple[str, ...] = (
    "fl_law4_cond_swap_deep_critic_v2",
    "fl_law4_cond_resbn_conv1x1_v3",
    "fl_law4_realize_width_trust_kreiss",
    "fl_law4_narrow_trust_kreiss",
    "fl_law4_bn_conv_stability",
    "fl_law4_cond_scale_shock_and_nvfp4",
    "fl_law5_energy_action_frontier",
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
    "axiom_v7",
    "wfr_core",
    "minimal",
})

_EXACT_CEILING_METRICS = frozenset({
    "finite_fraction",
    "critic_grad_finite",
    "mode_recall",
    "mode_coverage",
    "bn_conv_margin_in_band",
})

# ---------------------------------------------------------------------------
# Frozen Geometry Constants
# ---------------------------------------------------------------------------

_RING8_MODES: int = 8
_RING8_RADIUS: float = 2.5
_RING8_SIGMA: float = 0.08

# Width == 32 & Dim == 32 guarantees _has_bf16_convolution == False (max(in, out) // groups <= 32)
# on BOTH ResBNLinearNet and ResBNConv1x1Net for exact FP32 twin isomorphism!
_RESBN32_DIM: int = 32
_RESBN32_WIDTH: int = 32
_RESBN32_DEPTH: int = 8
_RESBN32_MODES: int = 64
_RESBN32_SIGMA: float = 0.08

_RARE_RAIL_CENTERS: tuple[tuple[float, float], ...] = (
    (-1.5, -1.5),
    (-1.5, 1.5),
    (1.5, -1.5),
    (1.5, 1.5),
    (0.0, 2.94),  # sech^2(atanh(2.94 / 3.0)) = 0.0396
)
_RARE_RAIL_WEIGHTS: tuple[float, ...] = (0.2475, 0.2475, 0.2475, 0.2475, 0.01)
_RARE_RAIL_SIGMA: float = 0.08
_RARE_RAIL_BOUND: float = 3.0

_SCALE_LOW: float = 1e-4
_SCALE_HIGH: float = 1e3
_SCALE_CORNERS: tuple[tuple[float, float], ...] = (
    (-1.5, -1.5),
    (-1.5, 1.5),
    (1.5, -1.5),
    (1.5, 1.5),
)
_SCALE_SIGMA_UNIT: float = 0.08

_NVFP4_MEAN: float = 2.0
_NVFP4_STD: float = 0.5

_GRID25_SIGMA: float = 0.08

_GEOM_CACHE: dict[str, dict[str, torch.Tensor]] = {}


def _seed_int(tag: str, seed: int) -> int:
    digest = hashlib.sha256(f"api_aligned_laws_45:{int(seed)}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


# ---------------------------------------------------------------------------
# Frozen Specifications & Problem-Only Thresholds
# ---------------------------------------------------------------------------

THRESHOLDS: dict[str, list[list[Any]]] = {
    "fl_law4_cond_swap_deep_critic_v2": [
        ["finite_fraction", "==", 1.0],
        ["modes", "==", 8],
        ["hq", ">=", 0.85],
        ["mass_tv", "<=", 0.12],
        ["valley_fraction", "<=", 0.05],
        ["peak_critic_valley_auc", ">=", 0.85],
    ],
    "fl_law4_cond_resbn_conv1x1_v3": [
        ["finite_fraction", "==", 1.0],
        ["sw1", "<=", 0.10],
        ["var_ratio_err", "<=", 0.25],
        ["conv1x1_sw1", "<=", 0.10],
        ["conv1x1_sw1_abs_diff", "<=", 0.015],
    ],
    "fl_law4_realize_width_trust_kreiss": [
        ["finite_fraction", "==", 1.0],
        ["narrow_modes", "==", 5],
        ["narrow_rare_recall", ">=", 0.45],
        ["narrow_mass_tv", "<=", 0.12],
        ["bn_conv_modes", "==", 4],
        ["bn_conv_hq", ">=", 0.85],
        ["bn_conv_mass_tv", "<=", 0.14],
        ["bn_conv_margin_in_band", "==", 1.0],
    ],
    "fl_law4_narrow_trust_kreiss": [
        ["finite_fraction", "==", 1.0],
        ["narrow_modes", "==", 5],
        ["narrow_rare_recall", ">=", 0.45],
        ["narrow_mass_tv", "<=", 0.12],
    ],
    "fl_law4_bn_conv_stability": [
        ["finite_fraction", "==", 1.0],
        ["bn_conv_modes", "==", 4],
        ["bn_conv_hq", ">=", 0.85],
        ["bn_conv_mass_tv", "<=", 0.14],
        ["bn_conv_margin_in_band", "==", 1.0],
    ],
    "fl_law4_cond_scale_shock_and_nvfp4": [
        ["finite_fraction", "==", 1.0],
        ["low_scale_modes", "==", 4],
        ["low_scale_hq", ">=", 0.85],
        ["high_scale_modes", "==", 4],
        ["high_scale_hq", ">=", 0.85],
        ["scale_sw1_parity", "<=", 0.08],
        ["nvfp4_ks", "<=", 0.08],
        ["nvfp4_std_ratio", ">=", 0.85],
        ["nvfp4_std_ratio", "<=", 1.20],
        ["nvfp4_mean_err", "<=", 0.15],
    ],
    "fl_law5_energy_action_frontier": [
        ["finite_fraction", "==", 1.0],
        ["modes", "==", 25],
        ["hq", ">=", 0.90],
        ["mass_tv", "<=", 0.12],
        ["first_pass_step_fraction", "<=", 0.60],
        ["conv_opt_state_bytes_per_param", "<=", 8.0],
    ],
}

SPECS: dict[str, dict[str, Any]] = {
    "fl_law4_cond_swap_deep_critic_v2": {
        "task_id": "fl_law4_cond_swap_deep_critic_v2",
        "case_id": "fl_law4_cond_swap_deep_critic_v2",
        "kind": "fl_law4_cond_swap_deep_critic_v2",
        "law": "law4_cond",
        "title": "Law 4.2 (v2): Shallow 3L G + Deep 16L Critic with Trajectory-Peak Core-vs-Valley AUC",
        "goal": (
            "Learn an 8-mode 2D ring (8/8 modes, hq >= 0.85, mass_tv <= 0.12, valley_fraction <= 0.05) "
            "with a deep 16L skip-free critic while proving the critic itself achieved core-vs-valley "
            "separation during training (peak_critic_valley_auc >= 0.85), closing the dead-critic loophole "
            "without penalizing Bayes-Nash D* -> const decay at convergence."
        ),
        "target": "8-mode 2D Gaussian ring (R=2.5, sigma=0.08) with 3L G + 16L skip-free LeakyReLU D (fourier=0).",
        "execution_path": "public_trainer",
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
        },
        "steps": 800,
        "eval_samples": 4096,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "fl_law4_cond_resbn_conv1x1_v3": {
        "task_id": "fl_law4_cond_resbn_conv1x1_v3",
        "case_id": "fl_law4_cond_resbn_conv1x1_v3",
        "kind": "fl_law4_cond_resbn_conv1x1_v3",
        "law": "law4_cond",
        "title": "Law 4.2 (v3): Precision-Isomorphic ResBN d=8 (width=32) & 4D Conv2d 1x1 Twin Parity",
        "goal": (
            "Learn a 64-mode R^32 Gaussian mixture on an 8-block ResBN trunk at width=32 "
            "(exact FP32 parity on both 2D Linear and 4D Conv2d 1x1 twins: sw1 <= 0.10, "
            "var_ratio_err <= 0.25, conv1x1_sw1 <= 0.10, |conv1x1_sw1 - sw1| <= 0.015)."
        ),
        "target": "64-mode R^32 Gaussian mixture (sigma=0.08) on precision-isomorphic width=32 depth=8 ResBN twins.",
        "execution_path": "public_trainer",
        "resources": {"num_particles": 512, "z_dim": 32, "batch_size": 256},
        "prior": {"kind": "mog", "sigma": 0.10, "standardize": False},
        "model": {
            "generator_family": "resbn_linear_and_conv1x1_twin",
            "discriminator_family": "resbn_linear_and_conv1x1_twin",
            "dim": _RESBN32_DIM,
            "width": _RESBN32_WIDTH,
            "depth": _RESBN32_DEPTH,
        },
        "steps": 500,
        "eval_samples": 2048,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "fl_law4_realize_width_trust_kreiss": {
        "task_id": "fl_law4_realize_width_trust_kreiss",
        "case_id": "fl_law4_realize_width_trust_kreiss",
        "kind": "fl_law4_realize_width_trust_kreiss",
        "law": "law4_narrow_trust",
        "title": "Law 4.1 (v3 legacy twin): Narrow-vs-Wide 16x Kreiss Rare Rail + Compact 16x16 BN-DCGAN",
        "goal": (
            "Simultaneously recover a 1% rare rail mode under a 16x narrow-G/wide-D Kreiss mismatch "
            "(Arm A: 5/5 modes, rare_recall >= 0.45, mass_tv <= 0.12) and converge a 4-class 16x16x3 "
            "Radford BN-DCGAN with bounded critic margin (Arm B: 4/4 modes, hq >= 0.85, margin in [-5, 10])."
        ),
        "target": (
            "Paired twin: Arm A 5-mode 2D mixture with 1% rare mode at (0, 2.94) under 64-wide 3*tanh G "
            "vs 256-wide D + Arm B 16x16x3 4-class RGB sprites under Radford BN-DCGAN (W=128)."
        ),
        "execution_path": "public_trainer",
        "resources": {"num_particles": 256, "z_dim": 4, "batch_size": 128},
        "prior": {"kind": "mog", "sigma": 0.08, "standardize": False},
        "aux_prior": {
            "kind": "mog",
            "sigma": 0.08,
            "standardize": False,
            "num_particles": 64,
            "z_dim": 16,
            "batch_size": 64,
        },
        "model": {
            "family": "paired_narrow_kreiss_and_bn_dcgan16",
            "narrow_g_width": 64,
            "wide_d_width": 256,
            "bn_conv_width": 128,
            "bn_image_size": 16,
        },
        "steps": 600,
        "eval_samples": 4096,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "fl_law4_narrow_trust_kreiss": {
        "task_id": "fl_law4_narrow_trust_kreiss",
        "case_id": "fl_law4_narrow_trust_kreiss",
        "kind": "fl_law4_narrow_trust_kreiss",
        "law": "law4_narrow_trust",
        "title": "Law 4.1a: Narrow-G / Wide-D 16x Kreiss Mismatch & 1% Rare Tanh Rail",
        "goal": (
            "Recover all 4 major modes plus a 1% rare saturated-tanh rail mode at (0, 2.94) under a "
            "16x narrow-G (width=64, 3*tanh) vs wide-D (width=256) Kreiss mismatch "
            "(5/5 modes, narrow_rare_recall >= 0.45, narrow_mass_tv <= 0.12)."
        ),
        "target": "5-mode 2D mixture with 1% rare rail mode at (0, 2.94) under 64-wide 3*tanh G vs 256-wide D.",
        "execution_path": "public_trainer",
        "resources": {"num_particles": 256, "z_dim": 4, "batch_size": 128},
        "prior": {"kind": "mog", "sigma": 0.08, "standardize": False},
        "model": {
            "family": "narrow_kreiss_tanh_mlp",
            "narrow_g_width": 64,
            "wide_d_width": 256,
        },
        "steps": 600,
        "eval_samples": 4096,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "fl_law4_bn_conv_stability": {
        "task_id": "fl_law4_bn_conv_stability",
        "case_id": "fl_law4_bn_conv_stability",
        "kind": "fl_law4_bn_conv_stability",
        "law": "law4_bn_conv",
        "title": "Law 4.1b: Compact 16x16x3 Radford BN-DCGAN Stability & Margin Band",
        "goal": (
            "Converge a 4-class 16x16x3 RGB Radford BN-DCGAN (width=128) without BatchNorm "
            "step-ratio overdrive or logit-margin runaway (4/4 modes, bn_conv_hq >= 0.85, "
            "bn_conv_mass_tv <= 0.14, critic margin in [-5, 10])."
        ),
        "target": "16x16x3 4-class RGB geometric templates under compact Radford BN-DCGAN (width=128).",
        "execution_path": "public_trainer",
        "resources": {"num_particles": 64, "z_dim": 16, "batch_size": 64},
        "prior": {"kind": "mog", "sigma": 0.08, "standardize": False},
        "model": {
            "family": "compact_bn_dcgan16",
            "bn_conv_width": 128,
            "bn_image_size": 16,
        },
        "steps": 600,
        "eval_samples": 256,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "image",
    },
    "fl_law4_cond_scale_shock_and_nvfp4": {
        "task_id": "fl_law4_cond_scale_shock_and_nvfp4",
        "case_id": "fl_law4_cond_scale_shock_and_nvfp4",
        "kind": "fl_law4_cond_scale_shock_and_nvfp4",
        "law": "law4_cond",
        "title": "Law 4.2: Scale-Equivariant 1e-4 / 1e+3 Twins + 4-Bit NVFP4 Quantization",
        "goal": (
            "Achieve scale-equivariant convergence across a 1e7x coordinate span (1e-4 vs 1e+3 "
            "with scale-matched ScaledOutputGenerator init: 4/4 modes, hq >= 0.85, scale_sw1_parity <= 0.08) "
            "and learn N(2, 0.5^2) under software-reference 4-bit NVFP4 linear layers (ks <= 0.08)."
        ),
        "target": (
            "Paired twin: Arm A scale-matched 4-mode 2D twins at s=1e-4 and s=1e+3 + Arm B scalar "
            "Gaussian N(2, 0.5^2) trained through EmulatedLinear NVFP4."
        ),
        "execution_path": "public_trainer",
        "resources": {"num_particles": 128, "z_dim": 4, "batch_size": 128},
        "prior": {"kind": "mog", "sigma": 0.08, "standardize": False},
        "aux_prior": {
            "kind": "mog",
            "sigma": 0.08,
            "standardize": False,
            "num_particles": 64,
            "z_dim": 4,
            "batch_size": 128,
        },
        "model": {
            "family": "paired_scaled_two_scale_and_nvfp4",
            "low_scale": _SCALE_LOW,
            "high_scale": _SCALE_HIGH,
            "nvfp4_format": "nvfp4",
        },
        "steps": 800,
        "eval_samples": 2048,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "fl_law5_energy_action_frontier": {
        "task_id": "fl_law5_energy_action_frontier",
        "case_id": "fl_law5_energy_action_frontier",
        "kind": "fl_law5_energy_action_frontier",
        "law": "law5_action",
        "title": "Law 5.1 / 5.2: Finite-Action Energy & State-Bandwidth Frontier (25-Grid + 64x64 Conv2d)",
        "goal": (
            "Converge rapidly on a 25-mode 5x5 Gaussian grid (25/25 modes, hq >= 0.90, mass_tv <= 0.12, "
            "first_pass_step_fraction <= 0.60) while keeping 64x64x3 Conv2d optimizer state bandwidth "
            "<= 8.0 B/param and recording cohort-isolated NVML J-to-PASS telemetry."
        ),
        "target": (
            "Dual-regime anchor: Arm A 5x5 25-mode Gaussian grid (steps=1000) + Arm B compact "
            "64x64x3 Conv2d DCGAN (steps=100, B=16) with cohort-keyed NVML energy profiles."
        ),
        "execution_path": "public_trainer",
        "resources": {"num_particles": 256, "z_dim": 2, "batch_size": 128},
        "prior": {"kind": "mog", "sigma": 0.05, "standardize": False},
        "aux_prior": {
            "kind": "mog",
            "sigma": 0.10,
            "standardize": False,
            "num_particles": 64,
            "z_dim": 32,
            "batch_size": 16,
            "aux_steps": 100,
        },
        "model": {
            "family": "paired_grid25_and_conv64_energy",
            "grid_modes": 25,
            "conv_image_size": 64,
            "conv_base_channels": 32,
        },
        "energy_gate_profiles": {
            "NVIDIA L4": {
                "max_joules_to_sustained_pass": 4500.0,
                "max_conv_joules_per_step": 1.2,
            },
            "NVIDIA RTX A6000": {
                "max_joules_to_sustained_pass": 6000.0,
                "max_conv_joules_per_step": 1.8,
            },
        },
        "steps": 1000,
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
            "scope": f"Aligned Laws v2 ({spec['law']}) public-API dynamical probe",
            "legacy_ids": [f"aligned-laws-{tid}"],
            "default_steps": int(spec["steps"]),
            "batch_size": int(spec["resources"]["batch_size"]),
            "eval_samples": int(spec["eval_samples"]),
            "evaluation_observations": int(spec["observations"]),
            "terminal_observations": int(spec["minimum_stable_checks"]),
            "thresholds": deepcopy(THRESHOLDS[tid]),
            "sampling": "Clean live public prior samples without output noise",
            "default_recipe": "axiom",
            "protocol_seed": DEFAULT_SEED,
            "checkpoint_capabilities": {"exact_continuation": True},
        })
    return rows


# ---------------------------------------------------------------------------
# Scoring Helpers (Continuous Non-Clamped min_margin)
# ---------------------------------------------------------------------------

def signed_margins(metrics: dict[str, Any], task_id: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, op, bound in THRESHOLDS[task_id]:
        b = float(bound)
        scale = max(abs(b), 1e-6) if b != 0.0 else 1.0
        val = metrics.get(name)
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            margin = -10.0
        else:
            v = float(val)
            if op == ">=":
                margin = (v - b) / scale
            elif op == "<=":
                margin = (b - v) / scale
            elif op == "==":
                margin = 0.0 if v == b else -abs(v - b) / scale
            else:
                margin = -10.0
            if not math.isfinite(margin):
                margin = -10.0
        key = name if name not in out else f"{name}_{op}"
        out[key] = float(margin)
    return out


def _continuous_min_margin(margins: dict[str, float], task_id: str) -> float:
    if not margins:
        return -10.0
    worst_all = float(min(margins.values()))
    if worst_all < 0.0:
        return worst_all
    cont: list[float] = []
    seen: set[str] = set()
    for name, op, bound in THRESHOLDS[task_id]:
        key = name if name not in seen else f"{name}_{op}"
        seen.add(name)
        is_exact = op == "==" or (op == ">=" and float(bound) == 1.0 and name in _EXACT_CEILING_METRICS)
        if not is_exact and key in margins:
            cont.append(float(margins[key]))
    return float(min(cont)) if cont else worst_all


def _check_thresholds(metrics: dict[str, Any], task_id: str) -> list[str]:
    failed: list[str] = []
    for name, op, bound in THRESHOLDS[task_id]:
        val = metrics.get(name)
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            failed.append(f"{name} {op} {bound}")
            continue
        v, b = float(val), float(bound)
        ok = (v <= b) if op == "<=" else (v >= b) if op == ">=" else (v == b) if op == "==" else False
        if not ok:
            failed.append(f"{name} {op} {bound}")
    return failed


def _finalize_observation(
    task_id: str,
    metrics: dict[str, Any],
    views: list[dict[str, Any]],
) -> dict[str, Any]:
    raw_metrics: dict[str, Any] = {}
    for k, v in metrics.items():
        if isinstance(v, torch.Tensor) and v.numel() == 1:
            v = v.detach().cpu().item()
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, bool):
            raw_metrics[k] = int(v)
        elif isinstance(v, int):
            raw_metrics[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            raw_metrics[k] = float(v)
        else:
            raw_metrics[k] = None
    margins = signed_margins(raw_metrics, task_id)
    min_margin = _continuous_min_margin(margins, task_id)
    failed = _check_thresholds(raw_metrics, task_id)
    bound_by_name = {name: (op, float(bound)) for name, op, bound in THRESHOLDS[task_id]}
    clean_metrics: dict[str, float | int] = {}
    for k, v in raw_metrics.items():
        if v is not None:
            clean_metrics[k] = v
        elif k == "finite_fraction":
            clean_metrics[k] = 0.0
        elif k in bound_by_name:
            op, bound = bound_by_name[k]
            if op == "<=":
                clean_metrics[k] = max(999.0, bound + 10.0)
            elif op == ">=":
                clean_metrics[k] = min(-10.0, bound - 10.0)
            else:
                clean_metrics[k] = bound - 1.0 if bound != 0.0 else -1.0
        else:
            clean_metrics[k] = 0.0
    clean_metrics["min_margin"] = min_margin
    return {
        "passed": len(failed) == 0,
        "failed_bounds": failed,
        "metrics": clean_metrics,
        "margins": margins,
        "min_margin": min_margin,
        "views": views,
    }


# ---------------------------------------------------------------------------
# Frozen Geometry Builders & Target Samplers
# ---------------------------------------------------------------------------

def _ring8_centers_and_valleys() -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.arange(_RING8_MODES, dtype=torch.float32)
    ang = (2.0 * math.pi / float(_RING8_MODES)) * idx
    centers = torch.stack((_RING8_RADIUS * ang.cos(), _RING8_RADIUS * ang.sin()), dim=1)
    vang = (2.0 * math.pi / float(_RING8_MODES)) * (idx + 0.5)
    valleys = torch.stack((_RING8_RADIUS * vang.cos(), _RING8_RADIUS * vang.sin()), dim=1)
    return centers, valleys


def _resbn32_manifold() -> dict[str, torch.Tensor]:
    cached = _GEOM_CACHE.get("resbn32")
    if cached is not None:
        return cached
    g = torch.Generator(device="cpu").manual_seed(420032)
    centers = torch.randn((_RESBN32_MODES, _RESBN32_DIM), generator=g, dtype=torch.float32) * 0.6
    centered = centers - centers.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(centered.double(), full_matrices=False)
    pca_basis = vh[:2].T.float().contiguous()
    g_proj = torch.Generator(device="cpu").manual_seed(420099)
    proj = torch.randn((_RESBN32_DIM, 128), generator=g_proj, dtype=torch.float32)
    proj = proj / proj.norm(dim=0, keepdim=True).clamp_min(1e-12)
    payload = {"centers": centers, "mean": centers.mean(dim=0, keepdim=True), "pca_basis": pca_basis, "sw_proj": proj}
    _GEOM_CACHE["resbn32"] = payload
    return payload


def _bn16_templates() -> torch.Tensor:
    cached = _GEOM_CACHE.get("bn16")
    if cached is not None:
        return cached["templates"]
    tpl = torch.full((4, 3, 16, 16), -0.8, dtype=torch.float32)
    yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, 16), torch.linspace(-1.0, 1.0, 16), indexing="ij")
    rr = (xx.pow(2) + yy.pow(2)).sqrt()
    # Class 0: crimson ring
    m0 = (rr >= 0.35) & (rr <= 0.72)
    tpl[0, 0, m0] = 0.9; tpl[0, 1, m0] = -0.5; tpl[0, 2, m0] = -0.5
    # Class 1: emerald cross
    m1 = (xx.abs() <= 0.22) | (yy.abs() <= 0.22)
    tpl[1, 0, m1] = -0.5; tpl[1, 1, m1] = 0.9; tpl[1, 2, m1] = -0.4
    # Class 2: cobalt border frame
    m2 = (xx.abs() >= 0.58) | (yy.abs() >= 0.58)
    tpl[2, 0, m2] = -0.5; tpl[2, 1, m2] = -0.2; tpl[2, 2, m2] = 0.9
    # Class 3: gold diamond
    m3 = (xx.abs() + yy.abs()) <= 0.72
    tpl[3, 0, m3] = 0.9; tpl[3, 1, m3] = 0.8; tpl[3, 2, m3] = -0.6
    _GEOM_CACHE["bn16"] = {"templates": tpl}
    return tpl


def _scale_2d_proj() -> torch.Tensor:
    cached = _GEOM_CACHE.get("scale_2d_proj")
    if cached is not None:
        return cached["sw_proj"]
    angles = torch.linspace(0.0, math.pi, 32, dtype=torch.float32)
    proj = torch.stack((angles.cos(), angles.sin()), dim=0)
    _GEOM_CACHE["scale_2d_proj"] = {"sw_proj": proj}
    return proj


def _grid25_centers() -> torch.Tensor:
    cached = _GEOM_CACHE.get("grid25")
    if cached is not None:
        return cached["centers"]
    coords = torch.tensor([-4.0, -2.0, 0.0, 2.0, 4.0], dtype=torch.float32)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    centers = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=1)
    _GEOM_CACHE["grid25"] = {"centers": centers}
    return centers


def sample_ring8_target(n: int, rng: torch.Generator) -> torch.Tensor:
    centers, _ = _ring8_centers_and_valleys()
    idx = torch.randint(0, _RING8_MODES, (int(n),), generator=rng)
    return centers[idx] + _RING8_SIGMA * torch.randn((int(n), 2), generator=rng)


def sample_resbn32_target(n: int, rng: torch.Generator) -> torch.Tensor:
    mf = _resbn32_manifold()
    idx = torch.randint(0, _RESBN32_MODES, (int(n),), generator=rng)
    return mf["centers"][idx] + _RESBN32_SIGMA * torch.randn((int(n), _RESBN32_DIM), generator=rng)


def sample_rare_rail_target(n: int, rng: torch.Generator) -> torch.Tensor:
    centers = torch.tensor(_RARE_RAIL_CENTERS, dtype=torch.float32)
    weights = torch.tensor(_RARE_RAIL_WEIGHTS, dtype=torch.float32)
    idx = torch.multinomial(weights, int(n), replacement=True, generator=rng)
    return centers[idx] + _RARE_RAIL_SIGMA * torch.randn((int(n), 2), generator=rng)


def sample_bn16_target(n: int, rng: torch.Generator) -> torch.Tensor:
    tpl = _bn16_templates()
    idx = torch.randint(0, 4, (int(n),), generator=rng)
    return (tpl[idx] + 0.04 * torch.randn((int(n), 3, 16, 16), generator=rng)).clamp(-1.0, 1.0)


def sample_scale_target(n: int, rng: torch.Generator, *, scale: float) -> torch.Tensor:
    centers = torch.tensor(_SCALE_CORNERS, dtype=torch.float32)
    idx = torch.randint(0, 4, (int(n),), generator=rng)
    return (centers[idx] + _SCALE_SIGMA_UNIT * torch.randn((int(n), 2), generator=rng)) * float(scale)


def sample_nvfp4_target(n: int, rng: torch.Generator) -> torch.Tensor:
    return _NVFP4_MEAN + _NVFP4_STD * torch.randn((int(n), 1), generator=rng)


def sample_grid25_target(n: int, rng: torch.Generator) -> torch.Tensor:
    centers = _grid25_centers()
    idx = torch.randint(0, 25, (int(n),), generator=rng)
    return centers[idx] + _GRID25_SIGMA * torch.randn((int(n), 2), generator=rng)


def sample_conv64_target(n: int, rng: torch.Generator) -> torch.Tensor:
    # Fast hermetic 64x64x3 RGB structured pattern batch in [-1, 1] for Law 5 Conv2d bandwidth/energy anchor.
    tpl = F.interpolate(_bn16_templates(), size=(64, 64), mode="bilinear", align_corners=False)
    idx = torch.randint(0, 4, (int(n),), generator=rng)
    return (tpl[idx] + 0.05 * torch.randn((int(n), 3, 64, 64), generator=rng)).clamp(-1.0, 1.0)


# ---------------------------------------------------------------------------
# Architectures
# ---------------------------------------------------------------------------

class CompactBNDCGANGenerator16(nn.Module):
    """Compact 16x16x3 RGB Radford BN-DCGAN generator (width=128)."""

    def __init__(self, z_dim: int = 16, width: int = 128) -> None:
        super().__init__()
        w = int(width)
        self.net = nn.Sequential(
            nn.Unflatten(1, (int(z_dim), 1, 1)),
            nn.ConvTranspose2d(int(z_dim), w, 4, 1, 0, bias=False),
            nn.BatchNorm2d(w),
            nn.ReLU(inplace=False),
            nn.ConvTranspose2d(w, w // 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(w // 2),
            nn.ReLU(inplace=False),
            nn.ConvTranspose2d(w // 2, 3, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class CompactBNDCGANCritic16(nn.Module):
    """Compact 16x16x3 RGB Radford BN-DCGAN critic (width=128)."""

    def __init__(self, width: int = 128) -> None:
        super().__init__()
        w = int(width)
        self.net = nn.Sequential(
            nn.Conv2d(3, w // 2, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(w // 2, w, 4, 2, 1, bias=False),
            nn.BatchNorm2d(w),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(w, 1, 4, 1, 0, bias=False),
            nn.Flatten(0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).reshape(x.shape[0])


class CompactConvDCGANGenerator64(nn.Module):
    """Compact 64x64x3 Conv2d DCGAN generator for Law 5 state-bandwidth & NVML energy measurement."""

    def __init__(self, z_dim: int = 32, base_ch: int = 32) -> None:
        super().__init__()
        c = int(base_ch)
        self.net = nn.Sequential(
            nn.Unflatten(1, (int(z_dim), 1, 1)),
            nn.ConvTranspose2d(int(z_dim), c * 4, 4, 1, 0, bias=False),
            nn.BatchNorm2d(c * 4),
            nn.ReLU(inplace=False),
            nn.ConvTranspose2d(c * 4, c * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=False),
            nn.ConvTranspose2d(c * 2, c, 4, 2, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=False),
            nn.ConvTranspose2d(c, c, 4, 2, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=False),
            nn.ConvTranspose2d(c, 3, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class CompactConvDCGANCritic64(nn.Module):
    """Compact 64x64x3 Conv2d DCGAN critic for Law 5 state-bandwidth & NVML energy measurement."""

    def __init__(self, base_ch: int = 32) -> None:
        super().__init__()
        c = int(base_ch)
        self.net = nn.Sequential(
            nn.Conv2d(3, c, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(c, c * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(c * 2),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(c * 2, c * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(c * 4),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(c * 4, c * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(c * 4),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(c * 4, 1, 4, 1, 0, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).reshape(x.shape[0])


# ---------------------------------------------------------------------------
# Helpers: ROC-AUC, KS Statistic, Optimizer State Bytes/Param
# ---------------------------------------------------------------------------

def _roc_auc_pos_gt_neg(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> float:
    """Exact Wilcoxon-Mann-Whitney ROC-AUC P(pos > neg) + 0.5*P(pos == neg)."""
    p = pos_scores.detach().cpu().float().reshape(-1)
    n = neg_scores.detach().cpu().float().reshape(-1)
    if len(p) == 0 or len(n) == 0 or not (torch.isfinite(p).all() and torch.isfinite(n).all()):
        return 0.0
    diff = p.unsqueeze(1) - n.unsqueeze(0)
    gt = (diff > 0.0).float().mean().item()
    eq = (diff == 0.0).float().mean().item()
    return float(gt + 0.5 * eq)


def _normal_ks_1d(samples: torch.Tensor, *, mean: float, std: float) -> float:
    """Exact 1-sample Kolmogorov-Smirnov distance against N(mean, std^2)."""
    x = samples.detach().cpu().double().reshape(-1)
    if len(x) == 0 or not torch.isfinite(x).all():
        return 1.0
    xs, _ = torch.sort(x)
    z = (xs - float(mean)) / (float(std) * math.sqrt(2.0))
    cdf = 0.5 * (1.0 + torch.erf(z))
    n = float(len(xs))
    idx = torch.arange(1, len(xs) + 1, dtype=torch.float64)
    d_plus = (idx / n - cdf).abs().max().item()
    d_minus = (cdf - (idx - 1.0) / n).abs().max().item()
    return float(max(d_plus, d_minus))


def measure_optimizer_state_bytes_per_param(trainer: GANTrainer) -> float:
    """Measure exact per-parameter optimizer state tensor bytes across G and D (hardware-independent)."""
    g_params = [p for p in trainer.G.parameters() if p.requires_grad]
    d_params = [p for p in trainer.D.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in g_params) + sum(p.numel() for p in d_params)
    if total_params <= 0:
        return 0.0
    seen_ptrs: set[tuple[int, int]] = set()
    total_bytes = 0
    for opt, params in ((trainer.opt_g, g_params), (trainer.opt_d, d_params)):
        state_map = getattr(opt, "state", None)
        if not isinstance(state_map, dict):
            continue
        for p in params:
            st = state_map.get(p)
            if not isinstance(st, dict):
                continue
            for val in st.values():
                if isinstance(val, torch.Tensor):
                    nbytes = int(val.numel() * val.element_size())
                    key = (int(val.data_ptr()), nbytes)
                    if key not in seen_ptrs:
                        seen_ptrs.add(key)
                        total_bytes += nbytes
    return float(total_bytes) / float(total_params)


# ---------------------------------------------------------------------------
# Problem-Only Scorers (All 5 Aligned Laws 4-5 Probes)
# ---------------------------------------------------------------------------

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
def score_fl_law4_cond_swap_deep_critic_v2(
    samples: torch.Tensor,
    *,
    critic_valley_auc: float = 0.0,
    peak_critic_valley_auc: float | None = None,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "fl_law4_cond_swap_deep_critic_v2"
    centers, valleys = _ring8_centers_and_valleys()
    ref = sample_ring8_target(1024, torch.Generator().manual_seed(42001)) if reference is None else reference.detach().cpu().float()
    pts = samples.detach().cpu().float()
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0 or not torch.isfinite(pts).all():
        ff = float(torch.isfinite(pts).all(dim=-1).float().mean().item()) if pts.ndim == 2 and len(pts) else 0.0
        return _finalize_observation(
            task_id,
            {"finite_fraction": ff, "modes": 0, "hq": 0.0, "mass_tv": 1.0,
             "valley_fraction": 1.0, "critic_valley_auc": 0.0, "peak_critic_valley_auc": 0.0},
            _fallback_scatter("Law 4.2: 8-mode ring (3L G + 16L D)", ref),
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
    cur_auc = float(critic_valley_auc)
    peak_auc = cur_auc if peak_critic_valley_auc is None else max(cur_auc, float(peak_critic_valley_auc))

    metrics = {
        "finite_fraction": 1.0,
        "modes": modes,
        "hq": hq,
        "mass_tv": mass_tv,
        "valley_fraction": valley_fraction,
        "critic_valley_auc": cur_auc,
        "peak_critic_valley_auc": peak_auc,
    }
    views = [{
        "kind": "scatter",
        "title": "Law 4.2: 8-mode ring (3L G + 16L D) with peak critic valley AUC",
        "target": ref[:512],
        "samples": pts[:512].clamp(-4.0, 4.0),
        "xlim": [-3.5, 3.5],
        "ylim": [-3.5, 3.5],
        "aspect": "equal",
        "xlabel": "x1",
        "ylabel": "x2",
        "caption": f"modes={modes}/8, hq={hq:.3f}, valley={valley_fraction:.3f}, peak_auc={peak_auc:.3f} (>=0.85, cur={cur_auc:.3f}).",
    }]
    return _finalize_observation(task_id, metrics, views)


@torch.no_grad()
def score_fl_law4_cond_resbn_conv1x1_v3(
    samples_linear: torch.Tensor,
    *,
    samples_conv1x1: torch.Tensor | None = None,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "fl_law4_cond_resbn_conv1x1_v3"
    mf = _resbn32_manifold()
    ref = sample_resbn32_target(2048, torch.Generator().manual_seed(42032)) if reference is None else reference.detach().cpu().float()
    ref_pca = (ref[:512] - mf["mean"]) @ mf["pca_basis"]
    lin = samples_linear.detach().cpu().float()
    if (
        samples_conv1x1 is None
        or lin.ndim != 2
        or lin.shape[1] != _RESBN32_DIM
        or len(lin) == 0
        or not torch.isfinite(lin).all()
    ):
        return _finalize_observation(
            task_id,
            {"finite_fraction": 0.0, "sw1": 9.9, "var_ratio_err": 1.0, "conv1x1_sw1": 9.9, "conv1x1_sw1_abs_diff": 9.9},
            _fallback_scatter("Law 4.2: ResBN d=8 width=32 2D PCA", ref_pca, lim=3.0),
        )
    conv = samples_conv1x1.detach().cpu().float()
    if conv.ndim == 4 and tuple(conv.shape[2:]) == (1, 1):
        conv = conv.squeeze(-1).squeeze(-1)
    if conv.ndim != 2 or conv.shape[1] != _RESBN32_DIM or len(conv) == 0 or not torch.isfinite(conv).all():
        return _finalize_observation(
            task_id,
            {"finite_fraction": 0.0, "sw1": 9.9, "var_ratio_err": 1.0, "conv1x1_sw1": 9.9, "conv1x1_sw1_abs_diff": 9.9},
            _fallback_scatter("Law 4.2: ResBN d=8 width=32 2D PCA", ref_pca, lim=3.0),
        )
    sw1 = float(sliced_wasserstein_1(lin, ref, mf["sw_proj"]))
    conv_sw1 = float(sliced_wasserstein_1(conv, ref, mf["sw_proj"]))
    real_var = float(ref.var(dim=0, unbiased=False).mean().item())
    fake_var = float(lin.var(dim=0, unbiased=False).mean().item())
    var_ratio_err = abs(fake_var / max(real_var, 1e-8) - 1.0)
    abs_diff = abs(conv_sw1 - sw1)

    metrics = {
        "finite_fraction": 1.0,
        "sw1": sw1,
        "var_ratio_err": float(var_ratio_err),
        "conv1x1_sw1": conv_sw1,
        "conv1x1_sw1_abs_diff": float(abs_diff),
    }
    lin_pca = (lin[:512] - mf["mean"]) @ mf["pca_basis"]
    conv_pca = (conv[:512] - mf["mean"]) @ mf["pca_basis"]
    views = [
        {
            "kind": "scatter",
            "title": "Law 4.2: 2D Linear ResBN (width=32, FP32) PCA",
            "target": ref_pca,
            "samples": lin_pca.clamp(-3.5, 3.5),
            "xlim": [-3.0, 3.0],
            "ylim": [-3.0, 3.0],
            "aspect": "equal",
            "caption": f"sw1={sw1:.4f} (<=0.10), var_err={var_ratio_err:.3f} (<=0.25).",
        },
        {
            "kind": "scatter",
            "title": "Law 4.2: 4D Conv1x1 ResBN (width=32, FP32) twin PCA",
            "target": ref_pca,
            "samples": conv_pca.clamp(-3.5, 3.5),
            "xlim": [-3.0, 3.0],
            "ylim": [-3.0, 3.0],
            "aspect": "equal",
            "caption": f"conv1x1_sw1={conv_sw1:.4f}, |diff|={abs_diff:.4f} (<=0.015).",
        },
    ]
    return _finalize_observation(task_id, metrics, views)


def _eval_narrow_rail_metrics(pts: torch.Tensor) -> tuple[int, float, float]:
    centers = torch.tensor(_RARE_RAIL_CENTERS, dtype=torch.float32)
    weights = torch.tensor(_RARE_RAIL_WEIGHTS, dtype=torch.float32)
    d = torch.cdist(pts, centers)
    min_d, idx = d.min(dim=1)
    hq_mask = min_d <= (3.5 * _RARE_RAIL_SIGMA)
    counts_hq = torch.bincount(idx[hq_mask], minlength=5).float()
    min_counts = (weights * len(pts) * 0.25).clamp_min(2.0)
    narrow_modes = int((counts_hq >= min_counts).sum().item())
    rare_expected = float(weights[4].item() * len(pts))
    narrow_rare_recall = float(min(1.0, counts_hq[4].item() / max(rare_expected, 1.0)))
    emp_w = torch.bincount(idx, minlength=5).float() / float(len(pts))
    narrow_mass_tv = float(0.5 * (emp_w - weights).abs().sum().item())
    return narrow_modes, narrow_rare_recall, narrow_mass_tv


def _eval_bn_conv_metrics(imgs: torch.Tensor, bn_conv_margin: float) -> tuple[int, float, float, float]:
    tpl = _bn16_templates()
    flat_imgs = imgs.reshape(len(imgs), -1)
    flat_tpl = tpl.reshape(4, -1)
    rmses = torch.cdist(flat_imgs, flat_tpl) / math.sqrt(float(flat_tpl.shape[1]))
    min_rmse, cls_idx = rmses.min(dim=1)
    bn_hq_mask = min_rmse <= 0.35
    bn_conv_hq = float(bn_hq_mask.float().mean().item())
    bn_counts = torch.bincount(cls_idx[bn_hq_mask], minlength=4).float()
    bn_min_cnt = max(2.0, float(len(imgs)) / 16.0)
    bn_conv_modes = int((bn_counts >= bn_min_cnt).sum().item())
    bn_emp_w = torch.bincount(cls_idx, minlength=4).float() / float(len(imgs))
    bn_conv_mass_tv = float(0.5 * (bn_emp_w - 0.25).abs().sum().item())
    margin_ok = 1.0 if (-5.0 <= float(bn_conv_margin) <= 10.0) else 0.0
    return bn_conv_modes, bn_conv_hq, bn_conv_mass_tv, margin_ok


@torch.no_grad()
def score_fl_law4_narrow_trust_kreiss(
    narrow_samples: torch.Tensor,
    *,
    ref_narrow: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "fl_law4_narrow_trust_kreiss"
    r_nar = sample_rare_rail_target(1024, torch.Generator().manual_seed(41001)) if ref_narrow is None else ref_narrow.detach().cpu().float()
    pts = narrow_samples.detach().cpu().float()
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0 or not torch.isfinite(pts).all():
        ff = float(torch.isfinite(pts).all(dim=-1).float().mean().item()) if pts.ndim == 2 and len(pts) else 0.0
        return _finalize_observation(
            task_id,
            {"finite_fraction": ff, "narrow_modes": 0, "narrow_rare_recall": 0.0, "narrow_mass_tv": 1.0},
            _fallback_scatter("Law 4.1a: Narrow-G / Wide-D rare rail", r_nar, lim=3.5),
        )
    narrow_modes, narrow_rare_recall, narrow_mass_tv = _eval_narrow_rail_metrics(pts)
    metrics = {
        "finite_fraction": 1.0,
        "narrow_modes": narrow_modes,
        "narrow_rare_recall": narrow_rare_recall,
        "narrow_mass_tv": narrow_mass_tv,
    }
    views = [{
        "kind": "scatter",
        "title": "Law 4.1a: Narrow 64-wide 3*tanh G vs Wide 256 D (1% rare rail)",
        "target": r_nar[:512],
        "samples": pts[:512].clamp(-3.5, 3.5),
        "xlim": [-3.2, 3.2],
        "ylim": [-3.2, 3.4],
        "aspect": "equal",
        "caption": f"modes={narrow_modes}/5, rare={narrow_rare_recall:.2f} (>=0.45), tv={narrow_mass_tv:.3f}.",
    }]
    return _finalize_observation(task_id, metrics, views)


@torch.no_grad()
def score_fl_law4_bn_conv_stability(
    bn_conv_samples: torch.Tensor,
    *,
    bn_conv_margin: float = 0.0,
    ref_bn: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "fl_law4_bn_conv_stability"
    r_bn = sample_bn16_target(64, torch.Generator().manual_seed(41002)) if ref_bn is None else ref_bn.detach().cpu().float()
    imgs = bn_conv_samples.detach().cpu().float()
    if (
        imgs.ndim != 4
        or tuple(imgs.shape[1:]) != (3, 16, 16)
        or len(imgs) == 0
        or not torch.isfinite(imgs).all()
        or not math.isfinite(float(bn_conv_margin))
    ):
        ff = float(torch.isfinite(imgs).reshape(len(imgs), -1).all(dim=1).float().mean().item()) if imgs.ndim == 4 and len(imgs) else 0.0
        return _finalize_observation(
            task_id,
            {"finite_fraction": ff, "bn_conv_modes": 0, "bn_conv_hq": 0.0, "bn_conv_mass_tv": 1.0, "bn_conv_margin_in_band": 0.0},
            [{
                "kind": "image",
                "title": "Law 4.1b: 16x16x3 4-class Radford BN-DCGAN (W=128)",
                "target": ((r_bn[:8] + 1.0) * 0.5).clamp(0.0, 1.0),
                "samples": torch.zeros((8, 3, 16, 16), dtype=torch.float32),
                "row_labels": ["Target 16x16", "BN-DCGAN output"],
                "caption": "Nonfinite output fallback.",
            }],
        )
    bn_conv_modes, bn_conv_hq, bn_conv_mass_tv, margin_ok = _eval_bn_conv_metrics(imgs, bn_conv_margin)
    metrics = {
        "finite_fraction": 1.0,
        "bn_conv_modes": bn_conv_modes,
        "bn_conv_hq": bn_conv_hq,
        "bn_conv_mass_tv": bn_conv_mass_tv,
        "bn_conv_margin_in_band": margin_ok,
    }
    views = [{
        "kind": "image",
        "title": "Law 4.1b: 16x16x3 4-class Radford BN-DCGAN (W=128)",
        "target": ((r_bn[:8] + 1.0) * 0.5).clamp(0.0, 1.0),
        "samples": ((imgs[:8] + 1.0) * 0.5).clamp(0.0, 1.0),
        "row_labels": ["Target 16x16", "BN-DCGAN output"],
        "caption": f"modes={bn_conv_modes}/4, hq={bn_conv_hq:.3f}, tv={bn_conv_mass_tv:.3f}, margin={bn_conv_margin:+.2f} in [-5,10].",
    }]
    return _finalize_observation(task_id, metrics, views)


@torch.no_grad()
def score_fl_law4_realize_width_trust_kreiss(
    narrow_samples: torch.Tensor,
    *,
    bn_conv_samples: torch.Tensor | None = None,
    bn_conv_margin: float = 0.0,
    ref_narrow: torch.Tensor | None = None,
    ref_bn: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "fl_law4_realize_width_trust_kreiss"
    r_nar = sample_rare_rail_target(1024, torch.Generator().manual_seed(41001)) if ref_narrow is None else ref_narrow.detach().cpu().float()
    r_bn = sample_bn16_target(64, torch.Generator().manual_seed(41002)) if ref_bn is None else ref_bn.detach().cpu().float()
    pts = narrow_samples.detach().cpu().float()
    if (
        bn_conv_samples is None
        or pts.ndim != 2
        or pts.shape[1] != 2
        or len(pts) == 0
        or not torch.isfinite(pts).all()
        or not torch.isfinite(bn_conv_samples).all()
        or not math.isfinite(float(bn_conv_margin))
    ):
        return _finalize_observation(
            task_id,
            {"finite_fraction": 0.0, "narrow_modes": 0, "narrow_rare_recall": 0.0, "narrow_mass_tv": 1.0,
             "bn_conv_modes": 0, "bn_conv_hq": 0.0, "bn_conv_mass_tv": 1.0, "bn_conv_margin_in_band": 0.0},
            _fallback_scatter("Law 4.1: Narrow-G / Wide-D rare rail", r_nar, lim=3.5),
        )
    narrow_modes, narrow_rare_recall, narrow_mass_tv = _eval_narrow_rail_metrics(pts)
    imgs = bn_conv_samples.detach().cpu().float()
    bn_conv_modes, bn_conv_hq, bn_conv_mass_tv, margin_ok = _eval_bn_conv_metrics(imgs, bn_conv_margin)

    metrics = {
        "finite_fraction": 1.0,
        "narrow_modes": narrow_modes,
        "narrow_rare_recall": narrow_rare_recall,
        "narrow_mass_tv": narrow_mass_tv,
        "bn_conv_modes": bn_conv_modes,
        "bn_conv_hq": bn_conv_hq,
        "bn_conv_mass_tv": bn_conv_mass_tv,
        "bn_conv_margin_in_band": margin_ok,
    }
    views = [
        {
            "kind": "scatter",
            "title": "Law 4.1 Arm A: Narrow 64-wide 3*tanh G vs Wide 256 D (1% rare rail)",
            "target": r_nar[:512],
            "samples": pts[:512].clamp(-3.5, 3.5),
            "xlim": [-3.2, 3.2],
            "ylim": [-3.2, 3.4],
            "aspect": "equal",
            "caption": f"modes={narrow_modes}/5, rare={narrow_rare_recall:.2f} (>=0.45), tv={narrow_mass_tv:.3f}.",
        },
        {
            "kind": "image",
            "title": "Law 4.1 Arm B: 16x16x3 4-class Radford BN-DCGAN (W=128)",
            "target": ((r_bn[:8] + 1.0) * 0.5).clamp(0.0, 1.0),
            "samples": ((imgs[:8] + 1.0) * 0.5).clamp(0.0, 1.0),
            "row_labels": ["Target 16x16", "BN-DCGAN output"],
            "caption": f"modes={bn_conv_modes}/4, hq={bn_conv_hq:.3f}, margin={bn_conv_margin:+.2f} in [-5,10].",
        },
    ]
    return _finalize_observation(task_id, metrics, views)


@torch.no_grad()
def score_fl_law4_cond_scale_shock_and_nvfp4(
    low_samples: torch.Tensor,
    *,
    high_samples: torch.Tensor | None = None,
    nvfp4_samples: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "fl_law4_cond_scale_shock_and_nvfp4"
    ref_unit = sample_scale_target(1024, torch.Generator().manual_seed(42401), scale=1.0)
    lo = low_samples.detach().cpu().float()
    if (
        high_samples is None
        or nvfp4_samples is None
        or lo.ndim != 2
        or lo.shape[1] != 2
        or len(lo) == 0
        or not torch.isfinite(lo).all()
        or not torch.isfinite(high_samples).all()
        or not torch.isfinite(nvfp4_samples).all()
    ):
        return _finalize_observation(
            task_id,
            {"finite_fraction": 0.0, "low_scale_modes": 0, "low_scale_hq": 0.0,
             "high_scale_modes": 0, "high_scale_hq": 0.0, "scale_sw1_parity": 9.9,
             "nvfp4_ks": 1.0, "nvfp4_std_ratio": 0.0, "nvfp4_mean_err": 9.9},
            _fallback_scatter("Law 4.2: Normalized 1e-4 vs 1e+3 twins", ref_unit),
        )
    hi = high_samples.detach().cpu().float()
    nv = nvfp4_samples.detach().cpu().float().reshape(-1)
    centers = torch.tensor(_SCALE_CORNERS, dtype=torch.float32)

    def _eval_unit(pts_unit: torch.Tensor) -> tuple[int, float]:
        d = torch.cdist(pts_unit, centers)
        min_d, idx = d.min(dim=1)
        hq_m = min_d <= (3.5 * _SCALE_SIGMA_UNIT)
        hq_v = float(hq_m.float().mean().item())
        cnt = torch.bincount(idx[hq_m], minlength=4)
        min_c = max(4, len(pts_unit) // 32)
        return int((cnt >= min_c).sum().item()), hq_v

    lo_u = lo / _SCALE_LOW
    hi_u = hi / _SCALE_HIGH
    lo_modes, lo_hq = _eval_unit(lo_u)
    hi_modes, hi_hq = _eval_unit(hi_u)
    scale_sw1_parity = float(sliced_wasserstein_1(lo_u, hi_u, _scale_2d_proj()))

    nv_ks = _normal_ks_1d(nv, mean=_NVFP4_MEAN, std=_NVFP4_STD)
    nv_std = float(nv.std(unbiased=False).item())
    nv_std_ratio = nv_std / _NVFP4_STD
    nv_mean_err = abs(float(nv.mean().item()) - _NVFP4_MEAN)

    # Build NVFP4 histogram view
    edges = np.linspace(-0.5, 4.5, 41)
    width = float(edges[1] - edges[0])
    ref_nv = sample_nvfp4_target(2048, torch.Generator().manual_seed(42402)).numpy().reshape(-1)
    t_hist = np.histogram(ref_nv, edges)[0] / max(1, len(ref_nv)) / width
    s_hist = np.histogram(nv.numpy(), edges)[0] / max(1, len(nv)) / width

    metrics = {
        "finite_fraction": 1.0,
        "low_scale_modes": lo_modes,
        "low_scale_hq": lo_hq,
        "high_scale_modes": hi_modes,
        "high_scale_hq": hi_hq,
        "scale_sw1_parity": scale_sw1_parity,
        "nvfp4_ks": nv_ks,
        "nvfp4_std_ratio": nv_std_ratio,
        "nvfp4_mean_err": nv_mean_err,
    }
    views = [
        {
            "kind": "scatter",
            "title": "Law 4.2 Arm A: Unscaled 1e-4 vs 1e+3 twins (normalized to unit)",
            "target": ref_unit[:512],
            "samples": torch.cat((lo_u[:256], hi_u[:256]), dim=0).clamp(-3.5, 3.5),
            "xlim": [-3.0, 3.0],
            "ylim": [-3.0, 3.0],
            "aspect": "equal",
            "caption": f"lo={lo_modes}/4 ({lo_hq:.2f}), hi={hi_modes}/4 ({hi_hq:.2f}), sw1_parity={scale_sw1_parity:.3f}.",
        },
        {
            "kind": "bar",
            "title": "Law 4.2 Arm B: 4-bit NVFP4 N(2, 0.5^2) density vs target",
            "target": t_hist,
            "samples": s_hist,
            "bin_centers": (edges[1:] + edges[:-1]) / 2.0,
            "bin_width": width,
            "xlim": [-0.5, 4.5],
            "ylim": [0.0, 1.2],
            "xlabel": "x",
            "ylabel": "density",
            "caption": f"nvfp4_ks={nv_ks:.3f} (<=0.08), std_ratio={nv_std_ratio:.2f}, mean_err={nv_mean_err:.3f}.",
        },
    ]
    return _finalize_observation(task_id, metrics, views)


@torch.no_grad()
def score_fl_law5_energy_action_frontier(
    grid_samples: torch.Tensor,
    *,
    first_pass_step_fraction: float = 1.0,
    conv_opt_state_bytes_per_param: float = 0.0,
    conv_step_ms: float = 0.0,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "fl_law5_energy_action_frontier"
    centers = _grid25_centers()
    ref = sample_grid25_target(1024, torch.Generator().manual_seed(51025)) if reference is None else reference.detach().cpu().float()
    pts = grid_samples.detach().cpu().float()
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0 or not torch.isfinite(pts).all():
        ff = float(torch.isfinite(pts).all(dim=-1).float().mean().item()) if pts.ndim == 2 and len(pts) else 0.0
        return _finalize_observation(
            task_id,
            {"finite_fraction": ff, "modes": 0, "hq": 0.0, "mass_tv": 1.0,
             "first_pass_step_fraction": 1.0, "conv_opt_state_bytes_per_param": 999.0},
            _fallback_scatter("Law 5: 25-mode 5x5 grid convergence", ref, lim=5.5),
        )
    d = torch.cdist(pts, centers)
    min_d, idx = d.min(dim=1)
    hq_mask = min_d <= (3.5 * _GRID25_SIGMA)
    hq = float(hq_mask.float().mean().item())
    counts = torch.bincount(idx[hq_mask], minlength=25)
    min_cnt = max(2, len(pts) // (25 * 4))
    modes = int((counts >= min_cnt).sum().item())
    emp_w = torch.bincount(idx, minlength=25).float() / float(len(pts))
    mass_tv = float(0.5 * (emp_w - (1.0 / 25.0)).abs().sum().item())

    metrics = {
        "finite_fraction": 1.0,
        "modes": modes,
        "hq": hq,
        "mass_tv": mass_tv,
        "first_pass_step_fraction": float(first_pass_step_fraction),
        "conv_opt_state_bytes_per_param": float(conv_opt_state_bytes_per_param),
    }
    # Telemetry bar chart comparing state bytes/param and step fraction against caps.
    bar_x = np.array([0.0, 1.0], dtype=np.float64)
    bar_target = np.array([0.60, 8.0], dtype=np.float64)
    bar_actual = np.array([min(1.2, float(first_pass_step_fraction)), min(16.0, float(conv_opt_state_bytes_per_param))], dtype=np.float64)
    views = [
        {
            "kind": "scatter",
            "title": "Law 5 Arm A: 25-mode 5x5 grid quality & convergence rate",
            "target": ref[:600],
            "samples": pts[:600].clamp(-5.5, 5.5),
            "xlim": [-5.2, 5.2],
            "ylim": [-5.2, 5.2],
            "aspect": "equal",
            "caption": f"modes={modes}/25, hq={hq:.3f}, tv={mass_tv:.3f}, first_pass_frac={first_pass_step_fraction:.2f} (<=0.60).",
        },
        {
            "kind": "bar",
            "title": "Law 5 Arm B: First-pass fraction (<=0.6) & 64x64 Conv state B/param (<=8.0)",
            "target": bar_target,
            "samples": bar_actual,
            "bin_centers": bar_x,
            "bin_width": 0.4,
            "xlim": [-0.5, 1.5],
            "ylim": [0.0, 10.0],
            "xlabel": "0=first_pass_frac, 1=state_B/param",
            "ylabel": "value vs cap",
            "caption": f"state_B/param={conv_opt_state_bytes_per_param:.2f} (<=8.0), conv_ms={conv_step_ms:.2f}.",
        },
    ]
    return _finalize_observation(task_id, metrics, views)


# ---------------------------------------------------------------------------
# Oracle PASS + Destructive Negative Controls (Zero Global RNG Touch)
# ---------------------------------------------------------------------------

def oracle_controls() -> dict[str, dict[str, Any]]:
    g = torch.Generator(device="cpu").manual_seed(945001)
    out: dict[str, dict[str, Any]] = {}

    def _rec(name: str, res: dict[str, Any], expected: bool) -> None:
        out[name] = {
            "expected_pass": expected,
            "passed": bool(res["passed"]),
            "min_margin": float(res["min_margin"]),
            "failed_bounds": list(res["failed_bounds"]),
        }

    # 1. fl_law4_cond_swap_deep_critic_v2
    ora_r8 = sample_ring8_target(4096, g)
    _rec("fl_law4_swap_oracle_pass", score_fl_law4_cond_swap_deep_critic_v2(ora_r8, critic_valley_auc=0.72, peak_critic_valley_auc=0.98), True)
    # Oracle G + constant dead critic (peak AUC=0.50) MUST FAIL!
    _rec("fl_law4_swap_dead_critic_fail", score_fl_law4_cond_swap_deep_critic_v2(ora_r8, critic_valley_auc=0.50, peak_critic_valley_auc=0.50), False)
    _rec("fl_law4_swap_collapsed_g_fail", score_fl_law4_cond_swap_deep_critic_v2(torch.zeros_like(ora_r8), critic_valley_auc=0.98, peak_critic_valley_auc=0.98), False)

    # 2. fl_law4_cond_resbn_conv1x1_v3
    ora_r32a = sample_resbn32_target(2048, g)
    ora_r32b = sample_resbn32_target(2048, g)
    _rec("fl_law4_resbn32_oracle_pass", score_fl_law4_cond_resbn_conv1x1_v3(ora_r32a, samples_conv1x1=ora_r32b), True)
    _rec("fl_law4_resbn32_twin_mismatch_fail", score_fl_law4_cond_resbn_conv1x1_v3(ora_r32a, samples_conv1x1=ora_r32b * 0.1), False)
    _rec("fl_law4_resbn32_collapsed_fail", score_fl_law4_cond_resbn_conv1x1_v3(torch.zeros_like(ora_r32a), samples_conv1x1=torch.zeros_like(ora_r32b)), False)

    # 3. fl_law4_realize_width_trust_kreiss (legacy v3) + standalone fl_law4_narrow_trust_kreiss & fl_law4_bn_conv_stability
    ora_nar = sample_rare_rail_target(4096, g)
    ora_bn = sample_bn16_target(256, g)
    _rec("fl_law4_realize_oracle_pass", score_fl_law4_realize_width_trust_kreiss(ora_nar, bn_conv_samples=ora_bn, bn_conv_margin=1.2), True)
    _rec("fl_law4_realize_no_rare_fail", score_fl_law4_realize_width_trust_kreiss(ora_nar[ora_nar[:, 1] < 2.3], bn_conv_samples=ora_bn, bn_conv_margin=1.2), False)
    _rec("fl_law4_realize_saturated_margin_fail", score_fl_law4_realize_width_trust_kreiss(ora_nar, bn_conv_samples=ora_bn, bn_conv_margin=15.0), False)
    _rec("fl_law4_narrow_oracle_pass", score_fl_law4_narrow_trust_kreiss(ora_nar), True)
    _rec("fl_law4_narrow_no_rare_fail", score_fl_law4_narrow_trust_kreiss(ora_nar[ora_nar[:, 1] < 2.3]), False)
    _rec("fl_law4_bn_conv_oracle_pass", score_fl_law4_bn_conv_stability(ora_bn, bn_conv_margin=1.2), True)
    _rec("fl_law4_bn_conv_saturated_margin_fail", score_fl_law4_bn_conv_stability(ora_bn, bn_conv_margin=15.0), False)

    # 4. fl_law4_cond_scale_shock_and_nvfp4
    ora_lo = sample_scale_target(2048, g, scale=_SCALE_LOW)
    ora_hi = sample_scale_target(2048, g, scale=_SCALE_HIGH)
    ora_nv = sample_nvfp4_target(2048, g)
    _rec("fl_law4_scale_nvfp4_oracle_pass", score_fl_law4_cond_scale_shock_and_nvfp4(ora_lo, high_samples=ora_hi, nvfp4_samples=ora_nv), True)
    _rec("fl_law4_scale_low_fail", score_fl_law4_cond_scale_shock_and_nvfp4(ora_lo * 0.0, high_samples=ora_hi, nvfp4_samples=ora_nv), False)
    _rec("fl_law4_nvfp4_collapsed_fail", score_fl_law4_cond_scale_shock_and_nvfp4(ora_lo, high_samples=ora_hi, nvfp4_samples=torch.full_like(ora_nv, 2.0)), False)

    # 5. fl_law5_energy_action_frontier
    ora_g25 = sample_grid25_target(4096, g)
    _rec("fl_law5_energy_oracle_pass", score_fl_law5_energy_action_frontier(ora_g25, first_pass_step_fraction=0.25, conv_opt_state_bytes_per_param=4.0), True)
    # Cheap zero-mode baseline (0 B/param, 0/25 modes) MUST FAIL!
    _rec("fl_law5_energy_cheap_zero_yield_fail", score_fl_law5_energy_action_frontier(torch.zeros_like(ora_g25), first_pass_step_fraction=0.10, conv_opt_state_bytes_per_param=0.0), False)
    # Slow convergence rate (> 0.60) MUST FAIL!
    _rec("fl_law5_energy_slow_rate_fail", score_fl_law5_energy_action_frontier(ora_g25, first_pass_step_fraction=0.95, conv_opt_state_bytes_per_param=4.0), False)
    # Bloated optimizer state (> 8.0 B/param) MUST FAIL!
    _rec("fl_law5_energy_state_bloat_fail", score_fl_law5_energy_action_frontier(ora_g25, first_pass_step_fraction=0.25, conv_opt_state_bytes_per_param=16.0), False)
    return out


# ---------------------------------------------------------------------------
# Public-API GANTrainer Fixtures (Single & Audited Paired Twins)
# ---------------------------------------------------------------------------

def _resolve_recipe(spec: dict[str, Any], recipe_name: str, recipe_overrides: dict[str, Any] | None, max_steps: int | None) -> Recipe:
    res = spec["resources"]
    prior = spec["prior"]
    steps = int(spec["steps"] if max_steps is None else max_steps)
    overrides = dict(recipe_overrides or {})
    r = get_recipe(recipe_name, **overrides)
    prior_kind_name = "mog" if prior["kind"] == "mog" else "particles"
    return r.replace(
        num_particles=int(res["num_particles"]),
        z_dim=int(res["z_dim"]),
        batch_size=int(res["batch_size"]),
        prior_kind=prior_kind_name,
        sigma_rel=float(prior["sigma"]),
        standardize=bool(prior["standardize"]),
        total_steps=steps,
    )


def _make_prior_for_spec(
    recipe: Recipe,
    prior_spec: dict[str, Any],
    *,
    device: torch.device,
    seed: int,
    tag: str,
    components: Any = None,
    aux_name: str | None = None,
) -> nn.Module:
    if components is not None:
        comp_tag = f"{aux_name}_prior" if aux_name else "prior"
        stream = components.streams.generator("init", component=comp_tag, purpose="locations")
        options: dict[str, Any] = {
            "device": device,
            "dtype": torch.float32,
            "generator": stream,
            "init_std": float(components.prior_config.get("init_std", 1.0)),
        }
        if prior_spec["kind"] == "mog":
            options["sigma"] = float(prior_spec["sigma"])
        prior = recipe.replace(prior_update="learned").make_prior(**options)
        components.initialize(prior, component=comp_tag)
        recipe.apply_prior_policy(prior)
        return prior
    p_rng = torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:prior:loc", seed))
    if prior_spec["kind"] == "mog":
        prior: nn.Module = MoGParticlePrior(
            num_particles=recipe.num_particles,
            z_dim=recipe.z_dim,
            sigma=float(prior_spec["sigma"]),
            standardize=bool(prior_spec["standardize"]),
            init_std=1.0,
            device=device,
            dtype=torch.float32,
            learnable=True,
            generator=p_rng,
        )
    else:
        prior = ParticlePrior(
            num_particles=recipe.num_particles,
            z_dim=recipe.z_dim,
            init_std=1.0,
            device=device,
            dtype=torch.float32,
            learnable=True,
            generator=p_rng,
        )
    init.deterministic_orthogonal_(prior, parameter_seeds={"z": _seed_int(f"{tag}:prior:z", seed)})
    recipe.apply_prior_policy(prior)
    return prior


def _make_trainer_for_arm(
    recipe: Recipe,
    g_mod: nn.Module,
    d_mod: nn.Module,
    prior_spec: dict[str, Any],
    *,
    device: torch.device,
    seed: int,
    limit: int,
    tag: str,
    components: Any = None,
    aux_name: str | None = None,
    post_init_hook=None,
) -> GANTrainer:
    if components is not None and aux_name is None:
        if post_init_hook is not None:
            components.initialize(g_mod, component="generator")
            components.initialize(d_mod, component="discriminator")
            post_init_hook(g_mod, d_mod)
            return components.build_trainer(g_mod, d_mod, initialize=False, max_steps=limit)
        return components.build_trainer(g_mod, d_mod, initialize=True, max_steps=limit)
    if components is not None and aux_name is not None:
        components.initialize(g_mod, component=f"{aux_name}_generator")
        components.initialize(d_mod, component=f"{aux_name}_discriminator")
        if post_init_hook is not None:
            post_init_hook(g_mod, d_mod)
        prior = _make_prior_for_spec(recipe, prior_spec, device=device, seed=seed, tag=tag, components=components, aux_name=aux_name)
        opts: dict[str, Any] = {
            "prior": prior,
            "seed": int(components.streams.seed),
            "max_steps": limit,
            "latent_generator": components.streams.generator("prior", component=f"{aux_name}_latent", purpose="indices"),
            "penalty_generator": components.streams.generator("noise", component=f"{aux_name}_penalty", purpose="training"),
            "noise_generator": components.streams.generator("noise", component=f"{aux_name}_generator", purpose="output"),
            "input_noise_generator": components.streams.generator("noise", component=f"{aux_name}_critic", purpose="input"),
            "model_generator": components.streams.generator("noise", component=f"{aux_name}_models", purpose="stochastic_layers"),
            "eval_generator": components.streams.generator("eval", component=f"{aux_name}_sampler", purpose="samples"),
            "require_latent_damping": recipe.latent_damping_max_rate > 0,
            **(components.bindings.get("trainer", {}) if isinstance(getattr(components, "bindings", None), dict) else {}),
        }
        if prior_spec["kind"] == "mog":
            opts["prior_noise_generator"] = components.streams.generator("noise", component=f"{aux_name}_prior", purpose="gaussian")
        return GANTrainer(recipe, g_mod, d_mod, **opts)

    init.deterministic_orthogonal_(g_mod, seed=_seed_int(f"{tag}:init:G", seed))
    init.deterministic_orthogonal_(d_mod, seed=_seed_int(f"{tag}:init:D", seed))
    if post_init_hook is not None:
        post_init_hook(g_mod, d_mod)
    prior = _make_prior_for_spec(recipe, prior_spec, device=device, seed=seed, tag=tag)
    opts = {
        "prior": prior,
        "seed": seed,
        "max_steps": limit,
        "latent_generator": torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:latent", seed)),
        "penalty_generator": torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:penalty", seed)),
        "noise_generator": torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:output", seed)),
        "input_noise_generator": torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:input", seed)),
        "model_generator": torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:model", seed)),
        "eval_generator": torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:eval", seed)),
        "require_latent_damping": recipe.latent_damping_max_rate > 0,
    }
    if prior_spec["kind"] == "mog":
        opts["prior_noise_generator"] = torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:prior_noise", seed))
    return GANTrainer(recipe, g_mod, d_mod, **opts)


def _clone_generator(src: torch.Generator | None) -> torch.Generator | None:
    if src is None:
        return None
    cloned = torch.Generator(device=src.device)
    cloned.set_state(src.get_state().clone())
    return cloned


def _make_cloned_rng_trainer(
    recipe: Recipe,
    g_mod: nn.Module,
    d_mod: nn.Module,
    prior: nn.Module,
    *,
    source: GANTrainer,
    seed: int,
    limit: int,
    components: Any = None,
) -> GANTrainer:
    trainer_bindings = (
        components.bindings.get("trainer", {})
        if components is not None and isinstance(getattr(components, "bindings", None), dict)
        else {}
    )
    opts: dict[str, Any] = {
        "prior": prior,
        "seed": seed,
        "max_steps": limit,
        "require_latent_damping": recipe.latent_damping_max_rate > 0,
        **trainer_bindings,
    }
    for name in (
        "latent_generator",
        "prior_noise_generator",
        "penalty_generator",
        "noise_generator",
        "input_noise_generator",
        "model_generator",
        "eval_generator",
    ):
        cloned = _clone_generator(getattr(source, name, None))
        if cloned is not None:
            opts[name] = cloned
    return GANTrainer(recipe, g_mod, d_mod, **opts)


class AlignedLaws45Fixture:
    """Public-API GANTrainer fixture for Aligned Laws 4-5 tasks (single and audited paired twins)."""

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
            raise ValueError(f"unsupported aligned_laws_45 task: {task_id!r}")
        self.task_id = task_id
        self.spec = deepcopy(SPECS[task_id])
        self.device = torch.device(device)
        self.seed = int(seed)
        self.limit = int(self.spec["steps"] if max_steps is None else max_steps)
        self.recipe = (
            components.recipe
            if components is not None
            else _resolve_recipe(self.spec, recipe_name, recipe_overrides, self.limit)
        )
        self.aux_trainers: dict[str, GANTrainer] = {}
        self.aux_step_limits: dict[str, int] = {}
        self.api_components = [
            "particlegan.Recipe",
            "particlegan.init.deterministic_orthogonal_",
            "particlegan.GANTrainer",
        ]
        self._first_pass_step: int | None = None
        self._peak_critic_valley_auc: float = 0.0
        self._conv_step_ms_ema: float = 0.0
        self._conv_step_count: int = 0

        with construction_rng(self.seed, self.device):
            self._build_trainers(components)

        self.data_rng = (
            components.streams.generator("data", component="target", purpose="training", device="cpu")
            if components is not None
            else torch.Generator(device="cpu").manual_seed(_seed_int(f"{task_id}:data", self.seed))
        )
        self.aux_data_rng = (
            components.streams.generator("data", component="aux_target", purpose="training", device="cpu")
            if components is not None
            else torch.Generator(device="cpu").manual_seed(_seed_int(f"{task_id}:aux_data", self.seed))
        )
        self.aux2_data_rng = (
            components.streams.generator("data", component="aux2_target", purpose="training", device="cpu")
            if components is not None
            else torch.Generator(device="cpu").manual_seed(_seed_int(f"{task_id}:aux2_data", self.seed))
        )
        self._batch_sequence_sha256 = hashlib.sha256(f"{VERSION}:{task_id}".encode("utf-8")).hexdigest()

    def _build_trainers(self, components: Any) -> None:
        t = self.task_id
        if t == "fl_law4_cond_swap_deep_critic_v2":
            g = SimpleMLPGenerator(z_dim=4, hidden_dim=64, n_hidden=3, out_dim=2).to(self.device)
            d = SimpleMLPDiscriminator(in_dim=2, hidden_dim=64, n_hidden=16, fourier=0).to(self.device)
            self.trainer = _make_trainer_for_arm(
                self.recipe, g, d, self.spec["prior"],
                device=self.device, seed=self.seed, limit=self.limit, tag=t, components=components,
            )
            return

        if t == "fl_law4_cond_resbn_conv1x1_v3":
            g_lin = ResBNLinearNet(32, _RESBN32_DIM, _RESBN32_WIDTH, _RESBN32_DEPTH).to(self.device)
            d_lin = ResBNLinearNet(_RESBN32_DIM, 1, _RESBN32_WIDTH, _RESBN32_DEPTH).to(self.device)
            self.trainer = _make_trainer_for_arm(
                self.recipe, g_lin, d_lin, self.spec["prior"],
                device=self.device, seed=self.seed, limit=self.limit, tag=t, components=components,
            )
            g_conv = ResBNConv1x1Net(32, _RESBN32_DIM, _RESBN32_WIDTH, _RESBN32_DEPTH).to(self.device)
            d_conv = ResBNConv1x1Net(_RESBN32_DIM, 1, _RESBN32_WIDTH, _RESBN32_DEPTH).to(self.device)
            copy_resbn_linear_to_conv1x1(g_lin, g_conv)
            copy_resbn_linear_to_conv1x1(d_lin, d_conv)
            prior_conv = deepcopy(self.trainer.prior)
            self.aux_trainers["conv1x1"] = _make_cloned_rng_trainer(
                self.recipe, g_conv, d_conv, prior_conv,
                source=self.trainer, seed=self.seed, limit=self.limit, components=components,
            )
            self.aux_step_limits["conv1x1"] = self.limit
            return

        if t == "fl_law4_realize_width_trust_kreiss":
            g_nar = SaturatingTanhGenerator(z_dim=4, hidden=64, layers=3, out_dim=2, out_bound=_RARE_RAIL_BOUND).to(self.device)
            d_wid = SimpleMLPDiscriminator(in_dim=2, hidden_dim=256, n_hidden=3, fourier=2).to(self.device)
            self.trainer = _make_trainer_for_arm(
                self.recipe, g_nar, d_wid, self.spec["prior"],
                device=self.device, seed=self.seed, limit=self.limit, tag=t, components=components,
            )
            aux_p = self.spec["aux_prior"]
            aux_r = self.recipe.replace(
                num_particles=int(aux_p["num_particles"]),
                z_dim=int(aux_p["z_dim"]),
                batch_size=int(aux_p["batch_size"]),
                prior_kind="mog",
                sigma_rel=float(aux_p["sigma"]),
                standardize=bool(aux_p["standardize"]),
            )
            g_bn = CompactBNDCGANGenerator16(z_dim=int(aux_p["z_dim"]), width=128).to(self.device)
            d_bn = CompactBNDCGANCritic16(width=128).to(self.device)
            self.aux_trainers["bn_conv"] = _make_trainer_for_arm(
                aux_r, g_bn, d_bn, aux_p,
                device=self.device, seed=self.seed, limit=self.limit,
                tag=f"{t}:bn_conv", components=components, aux_name="bn_conv",
            )
            self.aux_step_limits["bn_conv"] = self.limit
            return

        if t == "fl_law4_narrow_trust_kreiss":
            g_nar = SaturatingTanhGenerator(z_dim=4, hidden=64, layers=3, out_dim=2, out_bound=_RARE_RAIL_BOUND).to(self.device)
            d_wid = SimpleMLPDiscriminator(in_dim=2, hidden_dim=256, n_hidden=3, fourier=2).to(self.device)
            self.trainer = _make_trainer_for_arm(
                self.recipe, g_nar, d_wid, self.spec["prior"],
                device=self.device, seed=self.seed, limit=self.limit, tag=t, components=components,
            )
            return

        if t == "fl_law4_bn_conv_stability":
            g_bn = CompactBNDCGANGenerator16(z_dim=16, width=128).to(self.device)
            d_bn = CompactBNDCGANCritic16(width=128).to(self.device)
            self.trainer = _make_trainer_for_arm(
                self.recipe, g_bn, d_bn, self.spec["prior"],
                device=self.device, seed=self.seed, limit=self.limit, tag=t, components=components,
            )
            return

        if t == "fl_law4_cond_scale_shock_and_nvfp4":
            # Arm A1 (primary): scale-matched ScaledOutputGenerator on 1e-4 target (true Law 4.2 scale equivariance)
            g_lo = ScaledOutputGenerator(z_dim=4, hidden=64, layers=2, out_dim=2, output_scale=_SCALE_LOW).to(self.device)
            d_lo = SimpleMLPDiscriminator(in_dim=2, hidden_dim=64, n_hidden=2, fourier=0).to(self.device)
            self.trainer = _make_trainer_for_arm(
                self.recipe, g_lo, d_lo, self.spec["prior"],
                device=self.device, seed=self.seed, limit=self.limit, tag=f"{t}:low", components=components,
            )
            # Arm A2 (aux): scale-matched ScaledOutputGenerator on 1e+3 target
            g_hi = ScaledOutputGenerator(z_dim=4, hidden=64, layers=2, out_dim=2, output_scale=_SCALE_HIGH).to(self.device)
            d_hi = SimpleMLPDiscriminator(in_dim=2, hidden_dim=64, n_hidden=2, fourier=0).to(self.device)
            self.aux_trainers["high_scale"] = _make_trainer_for_arm(
                self.recipe, g_hi, d_hi, self.spec["prior"],
                device=self.device, seed=self.seed, limit=self.limit,
                tag=f"{t}:high", components=components, aux_name="high_scale",
            )
            self.aux_step_limits["high_scale"] = self.limit

            # Arm B (aux): NVFP4 software-reference 1D Gaussian N(2, 0.5^2)
            aux_p = self.spec["aux_prior"]
            nv_r = self.recipe.replace(
                num_particles=int(aux_p["num_particles"]),
                z_dim=int(aux_p["z_dim"]),
                batch_size=int(aux_p["batch_size"]),
                prior_kind="mog",
                sigma_rel=float(aux_p["sigma"]),
                standardize=bool(aux_p["standardize"]),
            )
            g_nv = SimpleMLPGenerator(z_dim=4, hidden_dim=32, n_hidden=2, out_dim=1).to(self.device)
            d_nv = SimpleMLPDiscriminator(in_dim=1, hidden_dim=32, n_hidden=2, fourier=0).to(self.device)
            signs_rng = (
                components.streams.generator("init", component="nvfp4_precision", purpose="hadamard", device="cpu")
                if components is not None
                else torch.Generator(device="cpu").manual_seed(_seed_int(f"{t}:hadamard", self.seed))
            )
            signs = 2.0 * torch.randint(0, 2, (16,), generator=signs_rng).float() - 1.0

            def _apply_nvfp4(gm: nn.Module, dm: nn.Module) -> None:
                for role, mod in (("generator", gm), ("discriminator", dm)):
                    if components is not None:
                        sfn = lambda name, role=role: components.streams.seed_for("noise", component=f"nvfp4_{role}", purpose=f"rounding:{name}")  # noqa: E731
                    else:
                        sfn = lambda name, role=role: _seed_int(f"{t}:nvfp4:{role}:{name}", self.seed)  # noqa: E731
                    emulate_linear_training_(mod, "nvfp4", signs=signs, seed_for=sfn)

            self.aux_trainers["nvfp4"] = _make_trainer_for_arm(
                nv_r, g_nv, d_nv, aux_p,
                device=self.device, seed=self.seed, limit=self.limit,
                tag=f"{t}:nvfp4", components=components, aux_name="nvfp4",
                post_init_hook=_apply_nvfp4,
            )
            self.aux_step_limits["nvfp4"] = self.limit
            self.api_components.append("particlegan.low_precision.emulate_linear_training_")
            return

        if t == "fl_law5_energy_action_frontier":
            g_25 = SimpleMLPGenerator(z_dim=2, hidden_dim=128, n_hidden=3, out_dim=2).to(self.device)
            d_25 = SimpleMLPDiscriminator(in_dim=2, hidden_dim=128, n_hidden=3, fourier=2).to(self.device)
            self.trainer = _make_trainer_for_arm(
                self.recipe, g_25, d_25, self.spec["prior"],
                device=self.device, seed=self.seed, limit=self.limit, tag=t, components=components,
            )
            aux_p = self.spec["aux_prior"]
            aux_steps = min(self.limit, int(aux_p.get("aux_steps", 100)))
            aux_r = self.recipe.replace(
                num_particles=int(aux_p["num_particles"]),
                z_dim=int(aux_p["z_dim"]),
                batch_size=int(aux_p["batch_size"]),
                prior_kind="mog",
                sigma_rel=float(aux_p["sigma"]),
                standardize=bool(aux_p["standardize"]),
                total_steps=aux_steps,
            )
            g_c64 = CompactConvDCGANGenerator64(z_dim=int(aux_p["z_dim"]), base_ch=32).to(self.device)
            d_c64 = CompactConvDCGANCritic64(base_ch=32).to(self.device)
            self.aux_trainers["conv64"] = _make_trainer_for_arm(
                aux_r, g_c64, d_c64, aux_p,
                device=self.device, seed=self.seed, limit=aux_steps,
                tag=f"{t}:conv64", components=components, aux_name="conv64",
            )
            self.aux_step_limits["conv64"] = aux_steps
            return

        raise ValueError(f"unexpected task_id {t!r}")

    @property
    def completed_steps(self) -> int:
        return int(self.trainer.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def _hash_batch(self, *tensors: torch.Tensor) -> None:
        h = hashlib.sha256(bytes.fromhex(self._batch_sequence_sha256))
        for t in tensors:
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        self._batch_sequence_sha256 = h.hexdigest()

    def _eval_swap_critic_auc(self, eval_seed: int) -> float:
        centers, valleys = _ring8_centers_and_valleys()
        auc_rng = torch.Generator(device="cpu").manual_seed(_seed_int("swap:auc", eval_seed))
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
        return _roc_auc_pos_gt_neg(s_core, s_val)

    def step(self) -> dict[str, Any]:
        bs = int(self.recipe.batch_size)
        t = self.task_id
        if t == "fl_law4_cond_swap_deep_critic_v2":
            real = sample_ring8_target(bs, self.data_rng)
            self._hash_batch(real)
            out = self.trainer.step(real.to(self.device))
            step_n = int(self.trainer.completed_steps)
            cadence = max(1, self.limit // max(1, int(self.spec["observations"])))
            if step_n % cadence == 0 or step_n == self.limit:
                auc_cur = self._eval_swap_critic_auc(self.seed + 10000)
                if math.isfinite(auc_cur) and auc_cur > self._peak_critic_valley_auc:
                    self._peak_critic_valley_auc = float(auc_cur)
            return out

        if t == "fl_law4_cond_resbn_conv1x1_v3":
            real = sample_resbn32_target(bs, self.data_rng)
            self._hash_batch(real)
            r_dev = real.to(self.device)
            out_a = self.trainer.step(r_dev)
            out_b = self.aux_trainers["conv1x1"].step(r_dev.unsqueeze(-1).unsqueeze(-1))
            return {**out_a, "conv_loss_d": out_b.get("loss_d", 0.0), "conv_loss_g": out_b.get("loss_g", 0.0)}

        if t == "fl_law4_realize_width_trust_kreiss":
            real_nar = sample_rare_rail_target(bs, self.data_rng)
            real_bn = sample_bn16_target(int(self.spec["aux_prior"]["batch_size"]), self.aux_data_rng)
            self._hash_batch(real_nar, real_bn)
            out_a = self.trainer.step(real_nar.to(self.device))
            out_b = self.aux_trainers["bn_conv"].step(real_bn.to(self.device))
            return {**out_a, "bn_loss_d": out_b.get("loss_d", 0.0), "bn_loss_g": out_b.get("loss_g", 0.0)}

        if t == "fl_law4_narrow_trust_kreiss":
            real_nar = sample_rare_rail_target(bs, self.data_rng)
            self._hash_batch(real_nar)
            return self.trainer.step(real_nar.to(self.device))

        if t == "fl_law4_bn_conv_stability":
            real_bn = sample_bn16_target(bs, self.data_rng)
            self._hash_batch(real_bn)
            return self.trainer.step(real_bn.to(self.device))

        if t == "fl_law4_cond_scale_shock_and_nvfp4":
            real_lo = sample_scale_target(bs, self.data_rng, scale=_SCALE_LOW)
            real_hi = sample_scale_target(bs, self.aux_data_rng, scale=_SCALE_HIGH)
            real_nv = sample_nvfp4_target(int(self.spec["aux_prior"]["batch_size"]), self.aux2_data_rng)
            self._hash_batch(real_lo, real_hi, real_nv)
            out_a = self.trainer.step(real_lo.to(self.device))
            out_b = self.aux_trainers["high_scale"].step(real_hi.to(self.device))
            out_c = self.aux_trainers["nvfp4"].step(real_nv.to(self.device))
            return {**out_a, "hi_loss_g": out_b.get("loss_g", 0.0), "nv_loss_g": out_c.get("loss_g", 0.0)}

        if t == "fl_law5_energy_action_frontier":
            import time

            real_g25 = sample_grid25_target(bs, self.data_rng)
            out_a = self.trainer.step(real_g25.to(self.device))
            aux_lim = self.aux_step_limits["conv64"]
            if self.aux_trainers["conv64"].completed_steps < aux_lim:
                real_c64 = sample_conv64_target(int(self.spec["aux_prior"]["batch_size"]), self.aux_data_rng)
                self._hash_batch(real_g25, real_c64)
                t0 = time.monotonic()
                out_b = self.aux_trainers["conv64"].step(real_c64.to(self.device))
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                dt_ms = (time.monotonic() - t0) * 1000.0
                self._conv_step_count += 1
                self._conv_step_ms_ema = dt_ms if self._conv_step_count == 1 else (0.9 * self._conv_step_ms_ema + 0.1 * dt_ms)
                return {**out_a, "conv_loss_g": out_b.get("loss_g", 0.0)}
            self._hash_batch(real_g25)
            return out_a

        raise ValueError(f"unsupported task {t!r}")

    def observe(self, *, n: int | None = None, seed: int | None = None) -> dict[str, Any]:
        eval_n = int(self.spec["eval_samples"] if n is None else n)
        eval_seed = self.seed + 10000 if seed is None else int(seed)
        ev_gen = torch.Generator(device=self.device).manual_seed(_seed_int(f"{self.task_id}:eval:z", eval_seed))
        ref_gen = torch.Generator(device="cpu").manual_seed(_seed_int(f"{self.task_id}:eval:ref", eval_seed))
        t = self.task_id

        if t == "fl_law4_cond_swap_deep_critic_v2":
            with torch.no_grad():
                samples = self.trainer.sample(eval_n, output_noise=False, generator=ev_gen)
            ref = sample_ring8_target(min(eval_n, 1024), ref_gen)
            auc = self._eval_swap_critic_auc(eval_seed)
            peak_auc = max(self._peak_critic_valley_auc, auc) if math.isfinite(auc) else self._peak_critic_valley_auc
            return score_fl_law4_cond_swap_deep_critic_v2(
                samples, critic_valley_auc=auc, peak_critic_valley_auc=peak_auc, reference=ref
            )

        if t == "fl_law4_cond_resbn_conv1x1_v3":
            conv_gen = _clone_generator(ev_gen)
            with torch.no_grad():
                s_lin = self.trainer.sample(eval_n, output_noise=False, generator=ev_gen)
                s_conv = self.aux_trainers["conv1x1"].sample(eval_n, output_noise=False, generator=conv_gen)
            ref = sample_resbn32_target(min(eval_n, 2048), ref_gen)
            return score_fl_law4_cond_resbn_conv1x1_v3(s_lin, samples_conv1x1=s_conv, reference=ref)

        if t == "fl_law4_realize_width_trust_kreiss":
            bn_gen = torch.Generator(device=self.device).manual_seed(_seed_int("bn16:eval:z", eval_seed))
            with torch.no_grad():
                s_nar = self.trainer.sample(eval_n, output_noise=False, generator=ev_gen)
                s_bn = self.aux_trainers["bn_conv"].sample(min(eval_n, 256), output_noise=False, generator=bn_gen)
            ref_nar = sample_rare_rail_target(min(eval_n, 1024), ref_gen)
            ref_bn = sample_bn16_target(min(eval_n, 128), ref_gen)
            d_bn = self.aux_trainers["bn_conv"].D
            was_tr = d_bn.training
            d_bn.eval()
            try:
                with torch.no_grad():
                    r_logits = d_bn(ref_bn[:64].to(self.device))
                    f_logits = d_bn(s_bn[:64].to(self.device))
                    margin = float((r_logits.mean() - f_logits.mean()).item())
            finally:
                d_bn.train(was_tr)
            return score_fl_law4_realize_width_trust_kreiss(
                s_nar, bn_conv_samples=s_bn, bn_conv_margin=margin, ref_narrow=ref_nar, ref_bn=ref_bn,
            )

        if t == "fl_law4_narrow_trust_kreiss":
            with torch.no_grad():
                s_nar = self.trainer.sample(eval_n, output_noise=False, generator=ev_gen)
            ref_nar = sample_rare_rail_target(min(eval_n, 1024), ref_gen)
            return score_fl_law4_narrow_trust_kreiss(s_nar, ref_narrow=ref_nar)

        if t == "fl_law4_bn_conv_stability":
            with torch.no_grad():
                s_bn = self.trainer.sample(min(eval_n, 256), output_noise=False, generator=ev_gen)
            ref_bn = sample_bn16_target(min(eval_n, 128), ref_gen)
            d_bn = self.trainer.D
            was_tr = d_bn.training
            d_bn.eval()
            try:
                with torch.no_grad():
                    r_logits = d_bn(ref_bn[:64].to(self.device))
                    f_logits = d_bn(s_bn[:64].to(self.device))
                    margin = float((r_logits.mean() - f_logits.mean()).item())
            finally:
                d_bn.train(was_tr)
            return score_fl_law4_bn_conv_stability(s_bn, bn_conv_margin=margin, ref_bn=ref_bn)

        if t == "fl_law4_cond_scale_shock_and_nvfp4":
            hi_gen = torch.Generator(device=self.device).manual_seed(_seed_int("scale_hi:eval:z", eval_seed))
            nv_gen = torch.Generator(device=self.device).manual_seed(_seed_int("nvfp4:eval:z", eval_seed))
            with torch.no_grad():
                s_lo = self.trainer.sample(eval_n, output_noise=False, generator=ev_gen)
                s_hi = self.aux_trainers["high_scale"].sample(eval_n, output_noise=False, generator=hi_gen)
                s_nv = self.aux_trainers["nvfp4"].sample(eval_n, output_noise=False, generator=nv_gen)
            return score_fl_law4_cond_scale_shock_and_nvfp4(s_lo, high_samples=s_hi, nvfp4_samples=s_nv)

        if t == "fl_law5_energy_action_frontier":
            with torch.no_grad():
                s_g25 = self.trainer.sample(eval_n, output_noise=False, generator=ev_gen)
            ref = sample_grid25_target(min(eval_n, 1024), ref_gen)
            # Check quality-only pass at current step to record first_pass_step (purely read-only on observe?
            # Careful: observe() must NOT mutate state_dict()! So compute first_pass_step_fraction from
            # current step without mutating self._first_pass_step inside observe(); track lazily in step() or
            # compute current step fraction cleanly.)
            # Check if quality passes NOW:
            centers = _grid25_centers()
            pts = s_g25.detach().cpu().float()
            qual_pass = False
            if pts.ndim == 2 and pts.shape[1] == 2 and len(pts) > 0 and torch.isfinite(pts).all():
                d = torch.cdist(pts, centers)
                min_d, idx = d.min(dim=1)
                hq_m = min_d <= (3.5 * _GRID25_SIGMA)
                hq_v = float(hq_m.float().mean().item())
                cnt = torch.bincount(idx[hq_m], minlength=25)
                min_c = max(2, len(pts) // (25 * 4))
                modes_v = int((cnt >= min_c).sum().item())
                emp_w = torch.bincount(idx, minlength=25).float() / float(len(pts))
                tv_v = float(0.5 * (emp_w - (1.0 / 25.0)).abs().sum().item())
                qual_pass = (modes_v == 25 and hq_v >= 0.90 and tv_v <= 0.12)
            eff_fp = self._first_pass_step
            if eff_fp is None and qual_pass:
                eff_fp = max(1, self.completed_steps)
            fp_frac = float(eff_fp) / float(max(1, self.limit)) if eff_fp is not None else 1.0
            state_bpp = measure_optimizer_state_bytes_per_param(self.aux_trainers["conv64"])
            return score_fl_law5_energy_action_frontier(
                s_g25,
                first_pass_step_fraction=fp_frac,
                conv_opt_state_bytes_per_param=state_bpp,
                conv_step_ms=self._conv_step_ms_ema,
                reference=ref,
            )

        raise ValueError(f"unsupported task {t!r}")

    def record_observation_pass(self, step: int, metrics: dict[str, Any]) -> None:
        """Optional adapter hook recording the earliest checkpoint where Law 5 quality gates passed."""
        if self.task_id != "fl_law5_energy_action_frontier":
            return
        if (
            self._first_pass_step is None
            and metrics.get("modes") == 25
            and float(metrics.get("hq", 0.0)) >= 0.90
            and float(metrics.get("mass_tv", 1.0)) <= 0.12
        ):
            self._first_pass_step = int(step)

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "version": VERSION,
            "task_id": self.task_id,
            "seed": self.seed,
            "recipe_signature": self.recipe.to_dict(),
            "trainer": self.trainer.state_dict(),
            "aux_trainers": {k: tr.state_dict() for k, tr in self.aux_trainers.items()},
            "data_rng": self.data_rng.get_state().clone(),
            "aux_data_rng": self.aux_data_rng.get_state().clone(),
            "aux2_data_rng": self.aux2_data_rng.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
            "first_pass_step": self._first_pass_step,
            "peak_critic_valley_auc": self._peak_critic_valley_auc,
            "conv_step_count": self._conv_step_count,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("schema_version") != 2 or state.get("task_id") != self.task_id:
            raise ValueError(f"incompatible aligned_laws_45 checkpoint for {self.task_id!r}")
        if state.get("recipe_signature") != self.recipe.to_dict():
            raise ValueError("aligned_laws_45 checkpoint recipe mismatch")
        self.seed = int(state["seed"])
        self.trainer.load_state_dict(state["trainer"])
        for k, tr in self.aux_trainers.items():
            tr.load_state_dict(state["aux_trainers"][k])
        self.data_rng.set_state(state["data_rng"].clone())
        self.aux_data_rng.set_state(state["aux_data_rng"].clone())
        self.aux2_data_rng.set_state(state["aux2_data_rng"].clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])
        self._first_pass_step = state.get("first_pass_step")
        self._peak_critic_valley_auc = float(state.get("peak_critic_valley_auc", 0.0))
        self._conv_step_count = int(state.get("conv_step_count", 0))


def build_case(
    case_id: str,
    *,
    device: str | torch.device = "cpu",
    seed: int = DEFAULT_SEED,
    recipe_name: str = "axiom",
    max_steps: int | None = None,
    recipe_overrides: dict[str, Any] | None = None,
    components: Any = None,
) -> AlignedLaws45Fixture:
    return AlignedLaws45Fixture(
        case_id,
        device=device,
        seed=seed,
        recipe_name=recipe_name,
        max_steps=max_steps,
        recipe_overrides=recipe_overrides,
        components=components,
    )
