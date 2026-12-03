"""Public-API Aligned Laws (Schema v2) dynamical toy experiments for Laws 1, 2, and 3.

Seven strictly public-API (``GANTrainer`` / ``Recipe`` / ``UpdatePolicy``),
problem-only, method-agnostic dynamical probes implementing Stage 2 P1 repairs
and P2 new coverage for Aligned Laws 1-3:

1. ``fl_law3_obs_indep_mask_v2`` (Law 3.1 / P1.2):
   4-mode 2D corners lifted orthogonally into R^8 via full-spark orthonormal A (8x2),
   observed strictly through independent 4-of-8 block masks (M_1 _|_ M_2, p=0.50)
   via full unmodified ``GANTrainer`` on concatenated ``(x*m, m)`` inputs
   (strictly satisfying ``((1 - m) * x_obs) == 0`` with zero dropped pullback/transport
   and zero conditional-fiber hijacking). Catches naive 0.50*E[Y] shrinkage.
2. ``fl_law3_metric_intrinsic_d64_v2`` (Law 3.2 / P1.3):
   Multi-scale (4x widths) + 6:1 unequal-mass 5-mode 2D mixture (including distant
   8% orphan) embedded via Haar Q in O(64) into R^64 + 62D orthogonal nuisance.
3. ``fl_law2_dissip_codim1_v2`` (Law 2.2 intersect Law 4.3 / P1.4):
   Zero-thickness 2D circle (R=1.5) with smooth SiLU G+D gating non-canceling
   ``normal_rms_tail``, 4-quadrant ``normal_harmonic_ptp``, and public critic
   observables (``critic_whitened_slope_p99``, ``critic_whitened_slope_med``,
   ``critic_logit_gauge_abs``).
4. ``fl_law2_deriv_gn_vit_sprites_v3`` (Law 2.1/2.3/3.2 / P1.5):
   32x32x3 4-class RGB sprites with ResNet+GroupNorm + Patch-4 ViT critic adding
   public Law-2 observables including read-only forked-RNG ``penalty_grad_cos_ror``.
5. ``fl_law3_metric_orphan_d32_v3`` (Law 3.2 / P1.6):
   Haar-rotated R^32 4 multi-scale core modes + distant 8% orphan gating strictly
   Law 3.2 non-local & multi-scale transport (``core_scale_ratio_err <= 0.45``).
6. ``fl_law1_chart_smooth_and_atomic`` (Law 1.2 / P2.1):
   Audited paired twin combining Arm A (270-degree curved circular arc with 16
   zero-sigma ParticlePrior codes probing unseen k-NN chord midpoints) and Arm B
   (16-atom 4x4 hex codebook with sigma/Delta=0.03 jitter).
7. ``fl_law3_fiber_cond_and_bigan`` (Law 3.3 / P2.2):
   Audited paired twin combining Arm A (4-stratum drifting conditional Gaussian
   with outer-5% tail strata, alpha*B/T = 0.8 < 1) and Arm B (continuous 4-mode
   2D joint BiGAN (G(z), E(x), D(x, z)) catching discrete center-snapping).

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
    unwrap_prior,
)
from particlegan.optim.constraint_geometry import constraint_geometry_backward

from .api_four_laws_123 import (
    CompactSpriteGenerator,
    ResNetGroupNormViTCritic,
    SmoothSiLUCritic,
    SmoothSiLUGenerator,
    sprite_templates,
)
from .api_interpolation import (
    _saddle_surface_errors,
    knn_edges,
    knn_triangles,
    saddle_height,
    sample_saddle_target,
)
from .api_ring16 import BiGANEncoder, BiGANGenerator, BiGANJointCritic
from .reproducibility import DEFAULT_SEED, construction_rng

VERSION = "aligned-laws-123-v2"

TASKS: tuple[str, ...] = (
    "fl_law3_obs_indep_mask_v2",
    "fl_law3_metric_intrinsic_d64_v2",
    "fl_law2_dissip_codim1_v2",
    "fl_law2_deriv_gn_vit_sprites_v3",
    "fl_law2_deriv_smooth_vit",
    "fl_law3_metric_orphan_d32_v3",
    "fl_law1_chart_smooth_and_atomic",
    "fl_law3_fiber_cond_and_bigan",
    "fl_law3_cond_fiber_tail",
    "fl_law3_bigan_continuous_inv",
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
})

# ---------------------------------------------------------------------------
# Frozen Geometry Constants & Caches
# ---------------------------------------------------------------------------

_CORNERS_2D: tuple[tuple[float, float], ...] = (
    (-1.5, -1.5),
    (-1.5, 1.5),
    (1.5, -1.5),
    (1.5, 1.5),
)

_OBS8_DIM: int = 8
_OBS8_SIGMA: float = 0.08
_OBS8_MASKS: tuple[tuple[float, ...], ...] = (
    (1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0),
    (1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0),
    (0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
    (1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0),
    (0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0),
    (1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0),
    (0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0),
    (1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0),
    (0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0),
    (1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0),
    (0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0),
)

_INT64_AMB_DIM: int = 64
_INT64_CENTERS_2D: tuple[tuple[float, float], ...] = (
    (-1.8, -1.8),
    (-1.8, 1.8),
    (1.8, -1.8),
    (1.8, 1.8),
    (5.5, 0.0),
)
_INT64_SIGMAS: tuple[float, ...] = (0.05, 0.09, 0.14, 0.20, 0.08)
_INT64_WEIGHTS: tuple[float, ...] = (0.36, 0.26, 0.18, 0.12, 0.08)
_INT64_SIGMA_NUIS: float = 0.05

_CODIM1_RADIUS: float = 1.5

_ORPHAN32_DIM: int = 32
_ORPHAN32_CENTERS_2D: tuple[tuple[float, float], ...] = (
    (-2.2, -2.2),
    (-2.2, 2.2),
    (2.2, -2.2),
    (2.2, 2.2),
    (7.5, 0.0),
)
_ORPHAN32_SIGMAS: tuple[float, ...] = (0.05, 0.09, 0.15, 0.22, 0.08)
_ORPHAN32_WEIGHTS: tuple[float, ...] = (0.36, 0.26, 0.18, 0.12, 0.08)

_ARC_RADIUS: float = 2.0
_ARC_SPAN: float = 1.5 * math.pi  # 270 degrees
_ARC_NOISE: float = 0.02
_HEX16_SPACING: float = 0.80
_HEX16_JITTER_RATIO: float = 0.03

_FIBER_STRATA: int = 4
_FIBER_TAIL_RADIUS: float = math.sqrt(5.991464547107979)  # chi2_2(0.95)
_BIGAN4_SIGMA: float = 0.10

_GEOM_CACHE: dict[str, dict[str, torch.Tensor]] = {}


def _seed_int(tag: str, seed: int) -> int:
    digest = hashlib.sha256(f"api_aligned_laws_123:{int(seed)}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


# ---------------------------------------------------------------------------
# Frozen Specifications & Problem-Only Thresholds
# ---------------------------------------------------------------------------

THRESHOLDS: dict[str, list[list[Any]]] = {
    "fl_law3_obs_indep_mask_v2": [
        ["finite_fraction", "==", 1.0],
        ["modes", "==", 4],
        ["hq", ">=", 0.85],
        ["mass_tv", "<=", 0.14],
        ["off_plane_rms", "<=", 0.08],
        ["var_ratio_err", "<=", 0.20],
        ["center_shrinkage_err", "<=", 0.12],
    ],
    "fl_law3_metric_intrinsic_d64_v2": [
        ["finite_fraction", "==", 1.0],
        ["modes", "==", 5],
        ["orphan_recall", ">=", 0.50],
        ["intrinsic_hq", ">=", 0.85],
        ["intrinsic_core_eig_min", ">=", 0.30],
        ["mass_tv", "<=", 0.14],
        ["nuisance_rms_ratio", ">=", 0.60],
        ["nuisance_rms_ratio", "<=", 1.50],
    ],
    "fl_law2_dissip_codim1_v2": [
        ["finite_fraction", "==", 1.0],
        ["normal_rms_tail", "<=", 0.06],
        ["normal_harmonic_ptp", "<=", 0.10],
        ["critic_whitened_slope_p99", "<=", 4.0],
        ["critic_whitened_slope_med", ">=", 0.001],
        ["critic_logit_gauge_abs", "<=", 1.0],
        ["manifold_mae", "<=", 0.06],
        ["manifold_coverage", ">=", 0.9375],
        ["angular_tv", "<=", 0.15],
    ],
    "fl_law2_deriv_gn_vit_sprites_v3": [
        ["finite_fraction", "==", 1.0],
        ["critic_grad_finite", "==", 1.0],
        ["critic_whitened_slope_p99", "<=", 4.0],
        ["critic_whitened_slope_med", ">=", 0.001],
        ["critic_logit_gauge_abs", "<=", 1.0],
        ["mode_coverage", ">=", 1.0],
        ["sprite_hq", ">=", 0.85],
        ["template_rmse", "<=", 0.12],
        ["mass_tv", "<=", 0.14],
    ],
    "fl_law2_deriv_smooth_vit": [
        ["finite_fraction", "==", 1.0],
        ["critic_grad_finite", "==", 1.0],
        ["critic_whitened_slope_p99", "<=", 4.0],
        ["critic_whitened_slope_med", ">=", 0.001],
        ["critic_logit_gauge_abs", "<=", 1.0],
        ["penalty_grad_cos_ror", ">=", 0.90],
    ],
    "fl_law3_metric_orphan_d32_v3": [
        ["finite_fraction", "==", 1.0],
        ["modes", "==", 5],
        ["orphan_recall", ">=", 0.50],
        ["precision", ">=", 0.85],
        ["mass_tv", "<=", 0.14],
        ["core_scale_ratio_err", "<=", 0.45],
    ],
    "fl_law1_chart_smooth_and_atomic": [
        ["finite_fraction", "==", 1.0],
        ["endpoint_hq", ">=", 0.85],
        ["interp_hq", ">=", 0.80],
        ["interp_arc_bins", ">=", 22],
        ["midpoint_novelty", ">=", 0.20],
        ["saddle_bary_hq", ">=", 0.72],
        ["noisy_atom_recall", ">=", 0.94],
        ["noisy_mass_tv", "<=", 0.14],
    ],
    "fl_law3_fiber_cond_and_bigan": [
        ["finite_fraction", "==", 1.0],
        ["cond_tail_mean_err", "<=", 0.45],
        ["cond_tail_eig_min", ">=", 0.55],
        ["cond_tail_eig_max", "<=", 1.55],
        ["bigan_modes", "==", 4],
        ["bigan_hq", ">=", 0.88],
        ["bigan_recon_rmse", "<=", 0.12],
    ],
    "fl_law3_cond_fiber_tail": [
        ["finite_fraction", "==", 1.0],
        ["cond_tail_mean_err", "<=", 0.45],
        ["cond_tail_eig_min", ">=", 0.55],
        ["cond_tail_eig_max", "<=", 1.55],
    ],
    "fl_law3_bigan_continuous_inv": [
        ["finite_fraction", "==", 1.0],
        ["bigan_modes", "==", 4],
        ["bigan_hq", ">=", 0.88],
        ["bigan_recon_rmse", "<=", 0.12],
    ],
}

SPECS: dict[str, dict[str, Any]] = {
    "fl_law3_obs_indep_mask_v2": {
        "task_id": "fl_law3_obs_indep_mask_v2",
        "case_id": "fl_law3_obs_indep_mask_v2",
        "kind": "fl_law3_obs_indep_mask_v2",
        "law": "law3_obs",
        "title": "Law 3.1 (v2): Independent-Mask 4-of-8 Observation Recovery via Full GANTrainer",
        "goal": (
            "Recover an 8D full-spark lifted 4-mode Gaussian mixture observed only through "
            "independent 4-of-8 block masks (M_1 _|_ M_2, p=0.50) via unmodified GANTrainer "
            "without 0.50*E[Y] shrinkage collapse (4/4 modes, hq >= 0.85, var_ratio_err <= 0.20, "
            "center_shrinkage_err <= 0.12)."
        ),
        "target": (
            "4-mode 2D corners ((+-1.5, +-1.5), sigma=0.08) lifted orthogonally into R^8 via "
            "full-spark orthonormal A (8x2) and observed through independent 4-of-8 binary masks."
        ),
        "execution_path": "public_trainer",
        "resources": {"num_particles": 128, "z_dim": 4, "batch_size": 128},
        "prior": {"kind": "mog", "sigma": 0.05, "standardize": False},
        "model": {
            "family": "observation_mask_mlp_gan",
            "hidden": 64,
            "layers": 2,
            "out_dim": 8,
            "critic_in_dim": 16,
            "obs_prob": 0.50,
        },
        "steps": 1200,
        "eval_samples": 2048,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "fl_law3_metric_intrinsic_d64_v2": {
        "task_id": "fl_law3_metric_intrinsic_d64_v2",
        "case_id": "fl_law3_metric_intrinsic_d64_v2",
        "kind": "fl_law3_metric_intrinsic_d64_v2",
        "law": "law3_metric",
        "title": "Law 3.2 (v2): Multi-Scale + 6:1 Unequal-Mass + Orphan Intrinsic Subspace in R^64",
        "goal": (
            "Recover a 5-mode multi-scale (4x widths) 6:1 unequal-mass intrinsic 2D mixture "
            "with a distant 8% orphan embedded via Haar Q in O(64) into R^64 plus 62D nuisance "
            "(5/5 modes, orphan_recall >= 0.50, intrinsic_hq >= 0.85, intrinsic_core_eig_min >= 0.30)."
        ),
        "target": (
            "Haar-rotated R^64 embedding of 4 core modes (widths [0.05..0.20], weights [0.36..0.12]) "
            "plus distant 8% orphan at (+5.5, 0) and 62D orthogonal nuisance (sigma_nuis=0.05)."
        ),
        "execution_path": "public_trainer",
        "resources": {"num_particles": 256, "z_dim": 8, "batch_size": 128},
        "prior": {"kind": "mog", "sigma": 0.05, "standardize": False},
        "model": {
            "family": "simple_mlp",
            "hidden": 128,
            "layers": 3,
            "out_dim": 64,
            "in_dim": 64,
            "fourier": 0,
        },
        "steps": 1200,
        "eval_samples": 4096,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "fl_law2_dissip_codim1_v2": {
        "task_id": "fl_law2_dissip_codim1_v2",
        "case_id": "fl_law2_dissip_codim1_v2",
        "kind": "fl_law2_dissip_codim1_v2",
        "law": "law2_dissip",
        "title": "Law 2.2 / 4.3 (v2): Codim-1 Circle Non-Canceling Normal Dissipation & Critic Slope",
        "goal": (
            "Converge onto a zero-thickness 2D circle (R=1.5) without mean-canceling radial "
            "harmonics or dead/exploding critics (normal_rms_tail <= 0.06, normal_harmonic_ptp <= 0.10, "
            "1e-3 <= critic_whitened_slope_med, p99 <= 4.0, gauge <= 1.0)."
        ),
        "target": "Zero-thickness 1D circle x = 1.5*(cos theta, sin theta) in R^2 with smooth SiLU G+D.",
        "execution_path": "public_trainer",
        "resources": {"num_particles": 128, "z_dim": 2, "batch_size": 128},
        "prior": {"kind": "mog", "sigma": 0.05, "standardize": False},
        "model": {
            "family": "smooth_silu_mlp",
            "hidden": 64,
            "layers": 2,
            "out_dim": 2,
            "in_dim": 2,
        },
        "steps": 1200,
        "eval_samples": 2048,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "fl_law2_deriv_gn_vit_sprites_v3": {
        "task_id": "fl_law2_deriv_gn_vit_sprites_v3",
        "case_id": "fl_law2_deriv_gn_vit_sprites_v3",
        "kind": "fl_law2_deriv_gn_vit_sprites_v3",
        "law": "law2_slope",
        "title": "Law 2.1 (v3): 32x32 RGB Sprites with ResNet+GN+ViT Critic Slope & Gauge Control",
        "goal": (
            "Learn 4-class 32x32 RGB sprites under a ResNet+GroupNorm + Patch-4 ViT critic while "
            "maintaining scale-equivariant whitened slopes in [1e-3, 4.0] and anchored logit gauge <= 1.0 "
            "(decoupled from mixed-AD penalty_grad_cos_ror, which is gated on fl_law2_deriv_smooth_vit)."
        ),
        "target": "4-class uniform 32x32x3 RGB geometric sprites with sigma=0.02 pixel jitter.",
        "execution_path": "public_trainer",
        "resources": {"num_particles": 64, "z_dim": 8, "batch_size": 32},
        "prior": {"kind": "mog", "sigma": 0.05, "standardize": False},
        "model": {
            "family": "resnet_gn_vit_sprites32",
            "image_size": 32,
            "channels": 3,
            "gen_channels": 32,
            "critic_channels": 16,
            "vit_dim": 32,
            "vit_heads": 4,
            "patch_size": 4,
        },
        "steps": 1600,
        "eval_samples": 512,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "image",
    },
    "fl_law2_deriv_smooth_vit": {
        "task_id": "fl_law2_deriv_smooth_vit",
        "case_id": "fl_law2_deriv_smooth_vit",
        "kind": "fl_law2_deriv_smooth_vit",
        "law": "law2_deriv",
        "title": "Law 2.3: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness (Pure Law 2.3)",
        "goal": (
            "Verify unbiased mixed-derivative critic-penalty parameter gradients (K=32 stateless "
            "penalty_grad_cos_ror >= 0.90) with finite, bounded whitened slopes in [1e-3, 4.0] "
            "and logit gauge <= 1.0 on a smooth SiLU ResNet+GroupNorm + Patch-4 ViT critic "
            "(decoupled from Law 2.1 sprite convergence)."
        ),
        "target": "4-class uniform 32x32x3 RGB geometric sprites (sigma=0.02 jitter) with smooth SiLU+GN+SDPA ViT critic.",
        "execution_path": "public_trainer",
        "resources": {"num_particles": 64, "z_dim": 8, "batch_size": 32},
        "prior": {"kind": "mog", "sigma": 0.05, "standardize": False},
        "model": {
            "family": "smooth_silu_resnet_gn_vit_sprites32",
            "image_size": 32,
            "channels": 3,
            "gen_channels": 32,
            "critic_channels": 16,
            "vit_dim": 32,
            "vit_heads": 4,
            "patch_size": 4,
        },
        "steps": 600,
        "eval_samples": 512,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "image",
    },
    "fl_law3_metric_orphan_d32_v3": {
        "task_id": "fl_law3_metric_orphan_d32_v3",
        "case_id": "fl_law3_metric_orphan_d32_v3",
        "kind": "fl_law3_metric_orphan_d32_v3",
        "law": "law3_metric",
        "title": "Law 3.2 (v3): Haar-Rotated R^32 Multi-Scale Cores + Distant 8% Orphan (Pure Law 3.2)",
        "goal": (
            "Recover all 4 multi-scale core clusters (core_scale_ratio_err <= 0.45) and distant 8% "
            "orphan cluster (orphan_recall >= 0.50) in Haar-rotated R^32 without conflating P=256 "
            "full-32D Law-1.1 rank capacity."
        ),
        "target": (
            "Haar-rotated R^32 5-mode mixture: 4 core modes at (+-2.2, +-2.2) with widths "
            "[0.05, 0.09, 0.15, 0.22] and weights [0.36, 0.26, 0.18, 0.12] plus distant 8% orphan at (+7.5, 0)."
        ),
        "execution_path": "public_trainer",
        "resources": {"num_particles": 256, "z_dim": 32, "batch_size": 128},
        "prior": {"kind": "mog", "sigma": 0.05, "standardize": False},
        "model": {
            "family": "simple_mlp",
            "hidden": 192,
            "layers": 3,
            "out_dim": 32,
            "in_dim": 32,
            "fourier": 0,
        },
        "steps": 1200,
        "eval_samples": 6144,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "fl_law1_chart_smooth_and_atomic": {
        "task_id": "fl_law1_chart_smooth_and_atomic",
        "case_id": "fl_law1_chart_smooth_and_atomic",
        "kind": "fl_law1_chart_smooth_and_atomic",
        "law": "law1_chart",
        "title": "Law 1.2: Discrete-Continuous Chart Duality (12-Code Arc + 3D Saddle + Noisy 16-Atom Hex)",
        "goal": (
            "Simultaneously pass sparse 12-particle k=3 undirected chord interpolation on a 270-deg "
            "curved arc (Arm A: endpoint_hq >= 0.85, interp_hq >= 0.80 at tol=0.18, interp_arc_bins >= 22, "
            "midpoint_novelty >= 0.20), 3D curved saddle barycentric interpolation (Arm C: saddle_bary_hq >= 0.72), "
            "and noisy 16-atom hex codebook recovery (Arm B: noisy_atom_recall >= 0.94, noisy_mass_tv <= 0.14)."
        ),
        "target": (
            "Tri-arm chart duality: Arm A 270-deg arc (R=2.0, noise=0.02, 12 zero-sigma ParticlePrior codes, k=3), "
            "Arm B 4x4 hex 16-atom codebook (Delta=0.80, sigma/Delta=0.03), and Arm C 3D saddle sheet (32 zero-sigma codes)."
        ),
        "execution_path": "public_trainer",
        "resources": {"num_particles": 12, "z_dim": 2, "batch_size": 128},
        "prior": {
            "kind": "particle_cloud",
            "sigma": 0.0,
            "standardize": False,
            "exception_reason": "Law 1.2 Arm A probes 12 zero-sigma discrete latent codes interpolating a smooth 270-degree curved manifold.",
        },
        "aux_prior": {
            "kind": "mog",
            "sigma": 0.012,
            "standardize": False,
            "num_particles": 48,
            "z_dim": 2,
            "batch_size": 64,
        },
        "saddle_prior": {
            "kind": "particle_cloud",
            "sigma": 0.0,
            "standardize": False,
            "num_particles": 32,
            "z_dim": 2,
            "batch_size": 128,
            "exception_reason": "Law 1.2 Arm C probes 32 zero-sigma discrete codes on a curved 3D saddle simplex barycenter.",
        },
        "model": {
            "family": "tri_arm_arc12_saddle3d_hex16_mlp",
            "hidden": 64,
            "layers": 3,
            "out_dim": 2,
            "fourier": 2,
        },
        "steps": 900,
        "eval_samples": 2048,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "fl_law3_fiber_cond_and_bigan": {
        "task_id": "fl_law3_fiber_cond_and_bigan",
        "case_id": "fl_law3_fiber_cond_and_bigan",
        "kind": "fl_law3_fiber_cond_and_bigan",
        "law": "law3_cond_fiber",
        "title": "Law 3.3 (v3 legacy twin): Conditional Sparse-Tail Fibers + Continuous Joint BiGAN Inversion",
        "goal": (
            "Simultaneously recover outer-5% conditional fiber mean and covariance across 4 "
            "drifting strata (Arm A: cond_tail_mean_err <= 0.45, eig in [0.55, 1.55]) and "
            "continuous intra-mode round-trip reconstruction on a 4-mode joint BiGAN (Arm B: "
            "bigan_modes == 4, bigan_hq >= 0.88, bigan_recon_rmse <= 0.12)."
        ),
        "target": (
            "Paired twin: Arm A 4-stratum drifting conditional Gaussian Y|(t,c) ~ N(A_t c, Sigma_t) "
            "with B=64 (alpha*B/T = 0.8 < 1) + Arm B 4-mode continuous 2D BiGAN (G(z), E(x), D(x,z))."
        ),
        "execution_path": "public_components",
        "resources": {"num_particles": 64, "z_dim": 2, "batch_size": 64},
        "prior": {"kind": "mog", "sigma": 0.10, "standardize": False},
        "model": {
            "family": "paired_cond_fiber_and_bigan",
            "hidden": 64,
            "layers": 2,
            "strata": 4,
            "cond_dim": 2,
            "out_dim": 2,
        },
        "steps": 1000,
        "eval_samples": 2048,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "fl_law3_cond_fiber_tail": {
        "task_id": "fl_law3_cond_fiber_tail",
        "case_id": "fl_law3_cond_fiber_tail",
        "kind": "fl_law3_cond_fiber_tail",
        "law": "law3_cond_fiber",
        "title": "Law 3.3a: Conditional Outer-5% Tail-Fiber Identifiability (4 Drifting Strata)",
        "goal": (
            "Recover outer-5% conditional fiber mean and whitened residual covariance across 4 "
            "drifting strata under sparse-tail finite batches (alpha*B/T = 0.8 < 1; evaluated on "
            ">= 250 exact outer-5% tail contexts per stratum: cond_tail_mean_err <= 0.45, eig in [0.55, 1.55])."
        ),
        "target": (
            "4-stratum drifting conditional Gaussian Y|(t,c) ~ N(A_t c, Sigma_t) with B=64 "
            "and direct analytical outer-5% tail evaluation (512 tail contexts per stratum)."
        ),
        "execution_path": "public_components",
        "resources": {"num_particles": 64, "z_dim": 2, "batch_size": 64},
        "prior": {"kind": "mog", "sigma": 0.10, "standardize": False},
        "model": {
            "family": "cond_fiber_tail_mlp",
            "hidden": 64,
            "layers": 2,
            "strata": 4,
            "cond_dim": 2,
            "out_dim": 2,
        },
        "steps": 1000,
        "eval_samples": 2048,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "fl_law3_bigan_continuous_inv": {
        "task_id": "fl_law3_bigan_continuous_inv",
        "case_id": "fl_law3_bigan_continuous_inv",
        "kind": "fl_law3_bigan_continuous_inv",
        "law": "law3_bigan_inv",
        "title": "Law 3.3b: Continuous Bidirectional Fiber Inversion (4-Mode Joint BiGAN)",
        "goal": (
            "Learn a continuous 4-mode 2D joint BiGAN (G(z), E(x), D(x,z)) without discrete "
            "mode-center snapping (bigan_modes == 4, bigan_hq >= 0.88, bigan_recon_rmse <= 0.12)."
        ),
        "target": "4-mode continuous 2D Gaussian corners ((+-1.5, +-1.5), sigma=0.10) via joint BiGAN (G, E, D).",
        "execution_path": "public_components",
        "resources": {"num_particles": 64, "z_dim": 2, "batch_size": 64},
        "prior": {"kind": "mog", "sigma": 0.10, "standardize": False},
        "model": {
            "family": "bigan_continuous_joint_mlp",
            "hidden": 64,
            "layers": 2,
            "out_dim": 2,
            "fourier": 2,
        },
        "steps": 1000,
        "eval_samples": 2048,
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
# Scoring Helpers (Continuous Non-Clamped min_margin & Problem-Only Checks)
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

def _obs8_geom() -> dict[str, torch.Tensor]:
    cached = _GEOM_CACHE.get("obs8")
    if cached is not None:
        return cached
    # Deterministic full-spark orthonormal 8x2 lift: every 4-row submatrix has rank 2.
    angles = torch.tensor([0.15 + i * (math.pi / 8.0) for i in range(_OBS8_DIM)], dtype=torch.float64)
    raw = torch.stack((angles.cos(), angles.sin()), dim=1)
    q_full, r_mat = torch.linalg.qr(raw, mode="complete")
    if r_mat[0, 0] < 0:
        q_full[:, 0] = -q_full[:, 0]
    if r_mat[1, 1] < 0:
        q_full[:, 1] = -q_full[:, 1]
    a_mat = q_full[:, :2].float().contiguous()
    a_perp = q_full[:, 2:].float().contiguous()
    centers = torch.tensor(_CORNERS_2D, dtype=torch.float32)
    masks = torch.tensor(_OBS8_MASKS, dtype=torch.float32)
    target_var_trace = 2.0 * (1.5 * 1.5 + _OBS8_SIGMA * _OBS8_SIGMA)
    payload = {
        "A": a_mat,
        "A_perp": a_perp,
        "centers_2d": centers,
        "masks": masks,
        "target_var_trace": torch.tensor(target_var_trace, dtype=torch.float32),
    }
    _GEOM_CACHE["obs8"] = payload
    return payload


def _haar_ortho(dim: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    raw = torch.randn((dim, dim), generator=g, dtype=torch.float64)
    q, r = torch.linalg.qr(raw)
    signs = torch.where(torch.diag(r) >= 0, 1.0, -1.0)
    return (q * signs.unsqueeze(0)).float().contiguous()


def _int64_geom() -> dict[str, torch.Tensor]:
    cached = _GEOM_CACHE.get("int64")
    if cached is not None:
        return cached
    q = _haar_ortho(_INT64_AMB_DIM, 306402)
    payload = {
        "Q": q,
        "Q_int": q[:, :2].contiguous(),
        "Q_perp": q[:, 2:].contiguous(),
        "centers_2d": torch.tensor(_INT64_CENTERS_2D, dtype=torch.float32),
        "sigmas": torch.tensor(_INT64_SIGMAS, dtype=torch.float32),
        "weights": torch.tensor(_INT64_WEIGHTS, dtype=torch.float32),
    }
    _GEOM_CACHE["int64"] = payload
    return payload


def _orphan32_geom() -> dict[str, torch.Tensor]:
    cached = _GEOM_CACHE.get("orphan32")
    if cached is not None:
        return cached
    q = _haar_ortho(_ORPHAN32_DIM, 303203)
    payload = {
        "Q": q,
        "Q_int": q[:, :2].contiguous(),
        "centers_2d": torch.tensor(_ORPHAN32_CENTERS_2D, dtype=torch.float32),
        "sigmas": torch.tensor(_ORPHAN32_SIGMAS, dtype=torch.float32),
        "weights": torch.tensor(_ORPHAN32_WEIGHTS, dtype=torch.float32),
    }
    _GEOM_CACHE["orphan32"] = payload
    return payload


def _hex16_centers() -> torch.Tensor:
    cached = _GEOM_CACHE.get("hex16")
    if cached is not None:
        return cached["centers"]
    rows: list[list[float]] = []
    dy = _HEX16_SPACING * math.sqrt(3.0) / 2.0
    for r in range(4):
        for c in range(4):
            x = (c - 1.5 + (0.5 if (r % 2 == 1) else 0.0)) * _HEX16_SPACING
            y = (r - 1.5) * dy
            rows.append([x, y])
    centers = torch.tensor(rows, dtype=torch.float32)
    centers = centers - centers.mean(dim=0, keepdim=True)
    _GEOM_CACHE["hex16"] = {"centers": centers}
    return centers


def _fiber_params() -> dict[str, torch.Tensor]:
    cached = _GEOM_CACHE.get("fiber4")
    if cached is not None:
        return cached
    a_mats = torch.tensor(
        [
            [[0.85, 0.25], [-0.20, 0.70]],
            [[-0.75, 0.35], [0.30, 0.80]],
            [[0.60, -0.55], [0.50, 0.65]],
            [[-0.50, -0.60], [-0.45, 0.75]],
        ],
        dtype=torch.float32,
    )
    chol_mats = torch.tensor(
        [
            [[0.30, 0.0], [0.06, 0.18]],
            [[0.22, 0.0], [-0.07, 0.28]],
            [[0.26, 0.0], [0.08, 0.20]],
            [[0.20, 0.0], [-0.05, 0.25]],
        ],
        dtype=torch.float32,
    )
    cov_mats = torch.bmm(chol_mats, chol_mats.transpose(1, 2))
    payload = {"A": a_mats, "L": chol_mats, "Sigma": cov_mats}
    _GEOM_CACHE["fiber4"] = payload
    return payload


def sample_obs8_complete(n: int, rng: torch.Generator) -> torch.Tensor:
    geom = _obs8_geom()
    idx = torch.randint(0, 4, (int(n),), generator=rng)
    u = geom["centers_2d"][idx] + _OBS8_SIGMA * torch.randn((int(n), 2), generator=rng)
    return u @ geom["A"].T


def sample_obs8_masks(n: int, rng: torch.Generator) -> torch.Tensor:
    masks = _obs8_geom()["masks"]
    idx = torch.randint(0, len(masks), (int(n),), generator=rng)
    return masks[idx]


def sample_int64_target(n: int, rng: torch.Generator) -> torch.Tensor:
    geom = _int64_geom()
    idx = torch.multinomial(geom["weights"], int(n), replacement=True, generator=rng)
    sig = geom["sigmas"][idx].unsqueeze(1)
    u = geom["centers_2d"][idx] + sig * torch.randn((int(n), 2), generator=rng)
    nuis = _INT64_SIGMA_NUIS * torch.randn((int(n), _INT64_AMB_DIM - 2), generator=rng)
    return u @ geom["Q_int"].T + nuis @ geom["Q_perp"].T


def sample_codim1_target(n: int, rng: torch.Generator) -> torch.Tensor:
    theta = torch.rand((int(n),), generator=rng) * (2.0 * math.pi)
    return torch.stack((_CODIM1_RADIUS * theta.cos(), _CODIM1_RADIUS * theta.sin()), dim=1)


def sample_sprites_target(n: int, rng: torch.Generator) -> torch.Tensor:
    tpl = sprite_templates().float()
    idx = torch.randint(0, len(tpl), (int(n),), generator=rng)
    jitter = 0.02 * torch.randn((int(n), *tpl.shape[1:]), generator=rng)
    return (tpl[idx] + jitter).clamp(0.0, 1.0)


def sample_orphan32_target(n: int, rng: torch.Generator) -> torch.Tensor:
    geom = _orphan32_geom()
    idx = torch.multinomial(geom["weights"], int(n), replacement=True, generator=rng)
    sig = geom["sigmas"][idx].unsqueeze(1)
    u_full = sig * torch.randn((int(n), _ORPHAN32_DIM), generator=rng)
    u_full[:, :2] = geom["centers_2d"][idx] + u_full[:, :2]
    return u_full @ geom["Q"].T


def sample_arc270_target(n: int, rng: torch.Generator) -> torch.Tensor:
    theta = torch.rand((int(n),), generator=rng) * _ARC_SPAN
    r = _ARC_RADIUS + _ARC_NOISE * torch.randn((int(n),), generator=rng)
    return torch.stack((r * theta.cos(), r * theta.sin()), dim=1)


def sample_hex16_target(n: int, rng: torch.Generator) -> torch.Tensor:
    centers = _hex16_centers()
    idx = torch.randint(0, len(centers), (int(n),), generator=rng)
    jitter = _HEX16_SPACING * _HEX16_JITTER_RATIO
    return centers[idx] + jitter * torch.randn((int(n), 2), generator=rng)


def sample_fiber_batch(n: int, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    fp = _fiber_params()
    strata = torch.randint(0, _FIBER_STRATA, (int(n),), generator=rng)
    c = torch.randn((int(n), 2), generator=rng)
    eps = torch.randn((int(n), 2), generator=rng)
    mean = torch.bmm(fp["A"][strata], c.unsqueeze(-1)).squeeze(-1)
    noise = torch.bmm(fp["L"][strata], eps.unsqueeze(-1)).squeeze(-1)
    y = mean + noise
    return y, c, strata


def sample_fiber_tail_batch(per_stratum: int, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact analytical outer-5% tail draws (R^2 = r0^2 - 2*ln(U) via memoryless chi2_2) with balanced strata."""
    fp = _fiber_params()
    ps = max(1, int(per_stratum))
    n = ps * _FIBER_STRATA
    strata = torch.arange(_FIBER_STRATA, dtype=torch.long).repeat_interleave(ps)
    u = torch.rand((n,), generator=rng).clamp_min(1e-7)
    r = (_FIBER_TAIL_RADIUS * _FIBER_TAIL_RADIUS - 2.0 * torch.log(u)).sqrt()
    theta = torch.rand((n,), generator=rng) * (2.0 * math.pi)
    c = torch.stack((r * theta.cos(), r * theta.sin()), dim=1)
    eps = torch.randn((n, 2), generator=rng)
    mean = torch.bmm(fp["A"][strata], c.unsqueeze(-1)).squeeze(-1)
    noise = torch.bmm(fp["L"][strata], eps.unsqueeze(-1)).squeeze(-1)
    y = mean + noise
    return y, c, strata


def sample_bigan4_target(n: int, rng: torch.Generator) -> torch.Tensor:
    centers = torch.tensor(_CORNERS_2D, dtype=torch.float32)
    idx = torch.randint(0, 4, (int(n),), generator=rng)
    return centers[idx] + _BIGAN4_SIGMA * torch.randn((int(n), 2), generator=rng)


# ---------------------------------------------------------------------------
# Architectures
# ---------------------------------------------------------------------------

class ObservationMaskGenerator(nn.Module):
    """Wraps a complete-space generator to emit ``cat([x*m, m], -1)`` during training.

    Uses a step-bound mask set by the fixture before ``trainer.step`` so every
    forward within a step (D fake, G fake, pullback finite differences, and
    trust probes) shares the exact step-t fake mask ``m_fake`` (independent of
    real mask ``m_real``) with ``((1 - m) * x_obs) == 0`` strictly.
    """

    def __init__(self, backbone: nn.Module, obs_dim: int = _OBS8_DIM) -> None:
        super().__init__()
        self.backbone = backbone
        self.obs_dim = int(obs_dim)
        self._active_mask: torch.Tensor | None = None

    def set_active_mask(self, mask: torch.Tensor | None) -> None:
        self._active_mask = mask

    def raw_forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.backbone(z)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.backbone(z)
        if self._active_mask is None:
            m = torch.ones_like(x)
        else:
            m = self._active_mask.to(device=x.device, dtype=x.dtype)
            if m.shape[0] != x.shape[0]:
                reps = (x.shape[0] + m.shape[0] - 1) // m.shape[0]
                m = m.repeat(reps, 1)[: x.shape[0]]
        x_obs = x * m
        return torch.cat((x_obs, m), dim=-1)


class ConditionalFiberGenerator(nn.Module):
    """MLP generator conditioned on ``(c, one_hot(stratum))``."""

    def __init__(self, z_dim: int = 2, cond_dim: int = 2, strata: int = 4, hidden: int = 64, out_dim: int = 2) -> None:
        super().__init__()
        self.strata = int(strata)
        in_d = int(z_dim) + int(cond_dim) + int(strata)
        self.net = nn.Sequential(
            nn.Linear(in_d, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(out_dim)),
        )

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((z, cond), dim=-1))


class ConditionalFiberCritic(nn.Module):
    """MLP critic scoring ``(x, cond)``."""

    def __init__(self, x_dim: int = 2, cond_dim: int = 6, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(x_dim) + int(cond_dim), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), 1),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((x, cond), dim=-1)).squeeze(-1)


class SmoothResNetGroupNormViTCritic(ResNetGroupNormViTCritic):
    """Smooth SiLU variant of ResNetGroupNormViTCritic (zero LeakyReLU kinks; retains GN + LN + GELU + SDPA)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.stem(x))
        res = self.res_c2(F.silu(self.res_gn1(self.res_c1(h))))
        h = F.silu(self.res_gn2(h + res))
        h = F.silu(self.patch_gn(self.patch_down(h)))
        b, d, gh, gw = h.shape
        n_tok = gh * gw
        tok = h.flatten(2).transpose(1, 2) + self.pos_embed[:, :n_tok, :].to(dtype=h.dtype)
        q, k, v = self.qkv(self.ln1(tok)).chunk(3, dim=-1)
        q = q.reshape(b, n_tok, self.vit_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(b, n_tok, self.vit_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, n_tok, self.vit_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, n_tok, d)
        tok = tok + self.proj(attn)
        tok = tok + self.mlp(self.ln2(tok))
        return self.head(self.ln_out(tok.mean(dim=1))).squeeze(-1)


def _encode_fiber_cond(c: torch.Tensor, strata: torch.Tensor) -> torch.Tensor:
    oh = F.one_hot(strata.long(), num_classes=_FIBER_STRATA).to(device=c.device, dtype=c.dtype)
    return torch.cat((c, oh), dim=-1)


# ---------------------------------------------------------------------------
# Public Critic Observables (Read-Only Evaluator Probes, Zero State Mutation)
# ---------------------------------------------------------------------------

def _public_critic_observables(
    disc: nn.Module,
    x_real: torch.Tensor,
    x_fake: torch.Tensor,
) -> dict[str, float]:
    """Evaluate whitened critic input slopes and logit gauge read-only without mutating state."""
    was_training = disc.training
    disc.eval()
    try:
        xr = x_real.detach().float()
        xf = x_fake.detach().float()
        if not (torch.isfinite(xr).all() and torch.isfinite(xf).all()):
            return {
                "critic_grad_finite": 0.0,
                "critic_whitened_slope_p99": 999.0,
                "critic_whitened_slope_med": 0.0,
                "critic_logit_gauge_abs": 999.0,
            }
        flat_r = xr.reshape(xr.shape[0], -1)
        s_data = float(flat_r.var(dim=0, unbiased=False).mean().clamp_min(1e-8).sqrt().item())
        with torch.enable_grad():
            x_cat = torch.cat((xr, xf), dim=0).detach().requires_grad_(True)
            logits = disc(x_cat)
            if logits.ndim > 1:
                logits = logits.reshape(logits.shape[0], -1).mean(dim=-1)
            if not torch.isfinite(logits).all():
                return {
                    "critic_grad_finite": 0.0,
                    "critic_whitened_slope_p99": 999.0,
                    "critic_whitened_slope_med": 0.0,
                    "critic_logit_gauge_abs": 999.0,
                }
            grad_x = torch.autograd.grad(logits.sum(), x_cat, create_graph=False, retain_graph=False)[0]
        if not torch.isfinite(grad_x).all():
            return {
                "critic_grad_finite": 0.0,
                "critic_whitened_slope_p99": 999.0,
                "critic_whitened_slope_med": 0.0,
                "critic_logit_gauge_abs": 999.0,
            }
        norms = grad_x.reshape(grad_x.shape[0], -1).norm(dim=1)
        whitened = norms * s_data
        p99 = float(torch.quantile(whitened, 0.99).item())
        med = float(torch.median(whitened).item())
        n_r = xr.shape[0]
        gauge = float(abs(0.5 * (logits[:n_r].mean().item() + logits[n_r:].mean().item())))
        return {
            "critic_grad_finite": 1.0,
            "critic_whitened_slope_p99": p99,
            "critic_whitened_slope_med": med,
            "critic_logit_gauge_abs": gauge,
        }
    finally:
        disc.train(was_training)
        disc.zero_grad(set_to_none=True)


def _public_circle_normal_critic_observables(
    disc: nn.Module,
    x_circle: torch.Tensor,
) -> dict[str, float]:
    """Read-only pointwise radial normal-bundle telemetry ``|grad_x D(x) . n_hat(x)|`` on S^1_R."""
    was_training = disc.training
    disc.eval()
    dev = x_circle.device
    devices = ([torch.cuda.current_device()] if dev.index is None else [dev.index]) if dev.type == "cuda" else []
    fallback = {"critic_normal_grad_med": 999.0, "critic_normal_grad_p99": 999.0}
    try:
        xc = x_circle.detach().float()
        if xc.ndim != 2 or xc.shape[1] != 2 or len(xc) == 0 or not torch.isfinite(xc).all():
            return fallback
        with torch.random.fork_rng(devices=devices), torch.enable_grad():
            x_req = xc.clone().requires_grad_(True)
            logits = disc(x_req)
            if logits.ndim > 1:
                logits = logits.reshape(logits.shape[0], -1).mean(dim=-1)
            if not torch.isfinite(logits).all():
                return fallback
            grad_x = torch.autograd.grad(logits.sum(), x_req, create_graph=False, retain_graph=False)[0]
        if not torch.isfinite(grad_x).all():
            return fallback
        n_hat = xc / xc.norm(dim=1, keepdim=True).clamp_min(1e-6)
        radial = (grad_x.detach() * n_hat).sum(dim=1).abs()
        return {
            "critic_normal_grad_med": float(torch.median(radial).item()),
            "critic_normal_grad_p99": float(torch.quantile(radial, 0.99).item()),
        }
    finally:
        disc.train(was_training)
        disc.zero_grad(set_to_none=True)


def _rebind_cloned_penalty_critic(p_clone: Any, d_clone: nn.Module) -> None:
    """Rebind module identity maps on deep-copied critic penalties (CriticPenalty / UnifiedV15CriticPenalty)."""
    if hasattr(p_clone, "critic"):
        p_clone.critic = d_clone
    if hasattr(p_clone, "_names") and isinstance(p_clone._names, dict):
        p_clone._names = {id(m): name for name, m in d_clone.named_modules()}
    if hasattr(p_clone, "_verified_critics") and isinstance(p_clone._verified_critics, set):
        p_clone._verified_critics.clear()
    opt = getattr(p_clone, "optimizer", None)
    if opt is not None and hasattr(opt, "critic"):
        opt.critic = d_clone


def _penalty_grad_cos_ror_probe(
    disc: nn.Module,
    penalty: Any,
    x_real: torch.Tensor,
    x_fake: torch.Tensor,
    *,
    seed: int,
    num_probes: int = 32,
) -> float:
    """Read-only forked-RNG comparison of critic penalty param gradient vs exact RoR on a paired clone."""
    if penalty is None or not callable(penalty):
        return 0.0
    from contextlib import nullcontext
    from torch.nn.attention import SDPBackend, sdpa_kernel

    dev = next(disc.parameters()).device
    devices = [dev] if dev.type == "cuda" else []
    n_probes = max(1, int(num_probes))
    phi_step = 0.6180339887498949
    with torch.random.fork_rng(devices=devices, enabled=True):
        torch.manual_seed(int(seed))
        if dev.type == "cuda":
            torch.cuda.manual_seed(int(seed))
        d_clone, p_clone = deepcopy((disc, penalty))
        if next(d_clone.parameters()).device != dev:
            d_clone = d_clone.to(dev)
        _rebind_cloned_penalty_critic(p_clone, d_clone)
        d_clone.eval()
        xr = x_real[:4].detach().to(dev, dtype=torch.float32)
        xf = x_fake[:4].detach().to(dev, dtype=torch.float32)
        if not (torch.isfinite(xr).all() and torch.isfinite(xf).all()):
            return 0.0

        # Zero mean logit gauge on clone so pure slope-gradient faithfulness is isolated.
        with torch.no_grad():
            mean_logit = 0.5 * (d_clone(xr).mean() + d_clone(xf).mean())
            head = getattr(d_clone, "head", None)
            if isinstance(head, nn.Linear) and head.bias is not None and torch.isfinite(mean_logit):
                head.bias.sub_(mean_logit.to(head.bias.dtype))

        reg = getattr(p_clone, "regularizer", None)
        rec = getattr(reg, "record", None) or getattr(getattr(p_clone, "optimizer", None), "record", None)
        if rec is not None and hasattr(rec, "thermal_scale"):
            rec.thermal_scale = 1.0
        rec_snap = deepcopy(rec.__dict__) if rec is not None else None
        base_phase = (
            float(getattr(rec, "chord_phase", getattr(rec, "t1c_chord_phase", 0.0)))
            if rec is not None
            else 0.0
        )

        def _restore_record(probe_idx: int) -> None:
            if rec is None or rec_snap is None:
                return
            rec.__dict__.clear()
            rec.__dict__.update(deepcopy(rec_snap))
            next_phi = (base_phase + probe_idx * phi_step) % 1.0
            if hasattr(rec, "chord_phase"):
                rec.chord_phase = next_phi
            if hasattr(rec, "t1c_chord_phase"):
                rec.t1c_chord_phase = next_phi

        def _eval_pair() -> tuple[torch.Tensor | None, torch.Tensor | None]:
            params = [p for p in d_clone.parameters() if p.requires_grad]
            d_clone.zero_grad(set_to_none=True)
            with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
                xr_g = xr.detach().requires_grad_(True)
                xf_g = xf.detach().requires_grad_(True)
                lr = d_clone(xr_g)
                lf = d_clone(xf_g)
                gr = torch.autograd.grad(lr.sum(), xr_g, create_graph=True)[0]
                gf = torch.autograd.grad(lf.sum(), xf_g, create_graph=True)[0]
                ror_loss = 0.5 * (
                    gr.reshape(gr.shape[0], -1).pow(2).sum(dim=1).mean()
                    + gf.reshape(gf.shape[0], -1).pow(2).sum(dim=1).mean()
                )
                ror_grads = torch.autograd.grad(ror_loss, params, allow_unused=True)
            vec_ror = torch.cat([
                (g.detach().reshape(-1).float() if g is not None else torch.zeros(p.numel(), device=dev))
                for p, g in zip(params, ror_grads)
            ])
            if not torch.isfinite(vec_ror).all() or vec_ror.norm().item() <= 1e-12:
                return None, None

            acc = torch.zeros_like(vec_ror)
            n_valid = 0
            use_math_sdpa = False
            for probe_idx in range(n_probes):
                _restore_record(probe_idx)
                d_clone.zero_grad(set_to_none=True)

                def _run_one(force_math: bool):
                    ctx = sdpa_kernel(SDPBackend.MATH) if force_math else nullcontext()
                    with torch.enable_grad(), ctx:
                        ploss = p_clone(d_clone, xr, xf)
                        if isinstance(ploss, tuple):
                            ploss = ploss[0]
                        if not isinstance(ploss, torch.Tensor) or not torch.isfinite(ploss).all():
                            return "invalid"
                        if not ploss.requires_grad:
                            return None
                        return torch.autograd.grad(ploss, params, allow_unused=True)

                try:
                    p_grads = _run_one(use_math_sdpa)
                except (RuntimeError, NotImplementedError):
                    if use_math_sdpa:
                        return None, vec_ror
                    use_math_sdpa = True
                    _restore_record(probe_idx)
                    d_clone.zero_grad(set_to_none=True)
                    try:
                        p_grads = _run_one(True)
                    except Exception:
                        return None, vec_ror
                except Exception:
                    return None, vec_ror

                if p_grads == "invalid":
                    return None, vec_ror
                if p_grads is None:
                    continue
                vec_p = torch.cat([
                    (g.detach().reshape(-1).float() if g is not None else torch.zeros(p.numel(), device=dev))
                    for p, g in zip(params, p_grads)
                ])
                if not torch.isfinite(vec_p).all():
                    return None, vec_ror
                acc.add_(vec_p)
                n_valid += 1
            if n_valid == 0:
                return None, vec_ror
            return acc / float(n_valid), vec_ror

        g_pen, g_ror = _eval_pair()
        if g_ror is None:
            return 0.0
        # If upper-cap penalty is legitimately inactive below kappa, amplify clone head above kappa.
        if g_pen is None or g_pen.norm().item() <= 1e-10:
            head = getattr(d_clone, "head", None)
            if isinstance(head, nn.Linear):
                with torch.no_grad():
                    head.weight.mul_(25.0)
                    mean_logit = 0.5 * (d_clone(xr).mean() + d_clone(xf).mean())
                    if head.bias is not None and torch.isfinite(mean_logit):
                        head.bias.sub_(mean_logit.to(head.bias.dtype))
                g_pen, g_ror = _eval_pair()
        if g_pen is None or g_ror is None:
            return 0.0
        n_pen = float(g_pen.norm().item())
        n_ror = float(g_ror.norm().item())
        if n_pen <= 1e-12 or n_ror <= 1e-12:
            return 0.0
        cos = float(torch.dot(g_pen, g_ror).item() / (n_pen * n_ror))
        return cos if math.isfinite(cos) else 0.0


# ---------------------------------------------------------------------------
# Problem-Only Scorers (All 7 Aligned Laws 1-3 Probes)
# ---------------------------------------------------------------------------

def _make_fallback_scatter(title: str, target: torch.Tensor, lim: float = 3.0) -> list[dict[str, Any]]:
    return [{
        "kind": "scatter",
        "title": title,
        "target": target[:512].detach().cpu(),
        "samples": torch.zeros((4, 2), dtype=torch.float32),
        "xlim": [-lim, lim],
        "ylim": [-lim, lim],
        "aspect": "equal",
        "caption": "Nonfinite output fallback.",
    }]


@torch.no_grad()
def score_fl_law3_obs_indep_mask_v2(
    samples: torch.Tensor,
    *,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "fl_law3_obs_indep_mask_v2"
    geom = _obs8_geom()
    pts = samples.detach().cpu().float()
    if reference is None:
        ref = sample_obs8_complete(1024, torch.Generator().manual_seed(31001))
    else:
        ref = reference.detach().cpu().float()
    ref_2d = ref @ geom["A"]
    if pts.ndim != 2 or pts.shape[1] != _OBS8_DIM or len(pts) == 0 or not torch.isfinite(pts).all():
        ff = float(torch.isfinite(pts).all(dim=-1).float().mean().item()) if pts.ndim == 2 and len(pts) else 0.0
        return _finalize_observation(
            task_id,
            {"finite_fraction": ff, "modes": 0, "hq": 0.0, "mass_tv": 1.0,
             "off_plane_rms": 9.9, "var_ratio_err": 1.0, "center_shrinkage_err": 1.0},
            _make_fallback_scatter("Law 3.1: 2D subspace projection of unmasked G(z)", ref_2d),
        )
    u = pts @ geom["A"]
    perp = pts @ geom["A_perp"]
    off_plane_rms = float(perp.pow(2).sum(dim=1).mean().sqrt().item())
    centers = geom["centers_2d"]
    d = torch.cdist(u, centers)
    min_d, idx = d.min(dim=1)
    hq_mask = (min_d <= 3.5 * _OBS8_SIGMA) & (perp.norm(dim=1) <= 3.5 * _OBS8_SIGMA)
    hq = float(hq_mask.float().mean().item())
    counts = torch.bincount(idx[hq_mask], minlength=4).float()
    min_cnt = max(4, len(pts) // 32)
    modes = int((counts >= min_cnt).sum().item())
    emp_w = torch.bincount(idx, minlength=4).float() / float(len(pts))
    mass_tv = float(0.5 * (emp_w - 0.25).abs().sum().item())
    total_var = float(pts.var(dim=0, unbiased=False).sum().item())
    target_var = float(geom["target_var_trace"].item())
    var_ratio_err = abs(total_var / max(target_var, 1e-8) - 1.0)
    # Catch p*E[Y] center shrinkage directly: compare assigned mode-center radial norms.
    true_r = float(centers.norm(dim=1).mean().item())
    radii: list[float] = []
    for k in range(4):
        sel = u[idx == k]
        if len(sel) >= 4:
            radii.append(float(sel.mean(dim=0).norm().item()))
        else:
            radii.append(0.0)
    center_shrinkage_err = abs((sum(radii) / 4.0) / max(true_r, 1e-8) - 1.0)
    metrics = {
        "finite_fraction": 1.0,
        "modes": modes,
        "hq": hq,
        "mass_tv": mass_tv,
        "off_plane_rms": off_plane_rms,
        "var_ratio_err": float(var_ratio_err),
        "center_shrinkage_err": float(center_shrinkage_err),
    }
    views = [{
        "kind": "scatter",
        "title": "Law 3.1: Unmasked G(z) projected onto 2D intrinsic subspace (R^8)",
        "target": ref_2d[:512],
        "samples": u[:512].clamp(-3.5, 3.5),
        "xlim": [-3.0, 3.0],
        "ylim": [-3.0, 3.0],
        "aspect": "equal",
        "xlabel": "u1",
        "ylabel": "u2",
        "caption": f"modes={modes}/4, hq={hq:.3f}, var_err={var_ratio_err:.3f}, shrink_err={center_shrinkage_err:.3f}.",
    }]
    return _finalize_observation(task_id, metrics, views)


@torch.no_grad()
def score_fl_law3_metric_intrinsic_d64_v2(
    samples: torch.Tensor,
    *,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "fl_law3_metric_intrinsic_d64_v2"
    geom = _int64_geom()
    pts = samples.detach().cpu().float()
    ref = sample_int64_target(2048, torch.Generator().manual_seed(32064)) if reference is None else reference.detach().cpu().float()
    ref_2d = ref @ geom["Q_int"]
    if pts.ndim != 2 or pts.shape[1] != _INT64_AMB_DIM or len(pts) == 0 or not torch.isfinite(pts).all():
        ff = float(torch.isfinite(pts).all(dim=-1).float().mean().item()) if pts.ndim == 2 and len(pts) else 0.0
        return _finalize_observation(
            task_id,
            {"finite_fraction": ff, "modes": 0, "orphan_recall": 0.0, "intrinsic_hq": 0.0,
             "intrinsic_core_eig_min": 0.0, "mass_tv": 1.0, "nuisance_rms_ratio": 0.0},
            _make_fallback_scatter("Law 3.2: R^64 intrinsic 2D projection", ref_2d, lim=7.0),
        )
    u = pts @ geom["Q_int"]
    nuis = pts @ geom["Q_perp"]
    centers = geom["centers_2d"]
    sigmas = geom["sigmas"]
    weights = geom["weights"]
    d = torch.cdist(u, centers)
    scaled_d = d / sigmas.unsqueeze(0)
    min_sd, idx = scaled_d.min(dim=1)
    hq_mask = min_sd <= 3.5
    intrinsic_hq = float(hq_mask.float().mean().item())
    counts_hq = torch.bincount(idx[hq_mask], minlength=5).float()
    min_counts = (weights * len(pts) * 0.25).clamp_min(4.0)
    modes = int((counts_hq >= min_counts).sum().item())
    orphan_expected = float(weights[4].item() * len(pts))
    orphan_recall = float(min(1.0, counts_hq[4].item() / max(orphan_expected, 1.0)))
    emp_w = torch.bincount(idx, minlength=5).float() / float(len(pts))
    mass_tv = float(0.5 * (emp_w - weights).abs().sum().item())

    eig_mins: list[float] = []
    for k in range(4):
        sel = u[hq_mask & (idx == k)]
        if len(sel) < 12:
            eig_mins.append(0.0)
            continue
        centered = sel - sel.mean(dim=0, keepdim=True)
        cov = (centered.T @ centered) / float(len(sel))
        eigs = torch.linalg.eigvalsh(cov.double())
        ratio = float(eigs[0].item() / (float(sigmas[k].item()) ** 2))
        eig_mins.append(ratio)
    core_eig_min = float(min(eig_mins)) if eig_mins else 0.0

    nuis_rms = float(nuis.pow(2).mean().sqrt().item())
    nuisance_rms_ratio = nuis_rms / _INT64_SIGMA_NUIS
    metrics = {
        "finite_fraction": 1.0,
        "modes": modes,
        "orphan_recall": orphan_recall,
        "intrinsic_hq": intrinsic_hq,
        "intrinsic_core_eig_min": core_eig_min,
        "mass_tv": mass_tv,
        "nuisance_rms_ratio": float(nuisance_rms_ratio),
    }
    views = [{
        "kind": "scatter",
        "title": "Law 3.2: R^64 multi-scale + orphan intrinsic 2D projection",
        "target": ref_2d[:600],
        "samples": u[:600].clamp(-4.0, 8.0),
        "xlim": [-3.5, 7.5],
        "ylim": [-3.5, 3.5],
        "aspect": "equal",
        "xlabel": "u1",
        "ylabel": "u2",
        "caption": f"modes={modes}/5, orphan={orphan_recall:.2f}, eig_min={core_eig_min:.2f}, nuis={nuisance_rms_ratio:.2f}.",
    }]
    return _finalize_observation(task_id, metrics, views)


@torch.no_grad()
def score_fl_law2_dissip_codim1_v2(
    samples: torch.Tensor,
    *,
    quadrant_history: list[list[float]] | None = None,
    critic_obs: dict[str, float] | None = None,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "fl_law2_dissip_codim1_v2"
    pts = samples.detach().cpu().float()
    ref = sample_codim1_target(1024, torch.Generator().manual_seed(22001)) if reference is None else reference.detach().cpu().float()
    c_obs = critic_obs or {
        "critic_whitened_slope_p99": 0.0,
        "critic_whitened_slope_med": 0.0,
        "critic_logit_gauge_abs": 999.0,
    }
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0 or not torch.isfinite(pts).all():
        ff = float(torch.isfinite(pts).all(dim=-1).float().mean().item()) if pts.ndim == 2 and len(pts) else 0.0
        return _finalize_observation(
            task_id,
            {"finite_fraction": ff, "normal_rms_tail": 9.9, "normal_harmonic_ptp": 9.9,
             "critic_whitened_slope_p99": 999.0, "critic_whitened_slope_med": 0.0,
             "critic_logit_gauge_abs": 999.0, "critic_normal_grad_med": 999.0,
             "critic_normal_grad_p99": 999.0, "manifold_mae": 9.9,
             "manifold_coverage": 0.0, "angular_tv": 1.0},
            _make_fallback_scatter("Law 2.2: Codim-1 circle (R=1.5)", ref, lim=2.5),
        )
    r = pts.norm(dim=1)
    dr = r - _CODIM1_RADIUS
    normal_rms_tail = float(dr.pow(2).mean().sqrt().item())
    manifold_mae = float(dr.abs().mean().item())
    angles = torch.atan2(pts[:, 1], pts[:, 0]) % (2.0 * math.pi)
    bins16 = (angles / (2.0 * math.pi / 16.0)).long().clamp(0, 15)
    on_ring = dr.abs() <= 0.15
    counts16 = torch.bincount(bins16[on_ring], minlength=16).float()
    min_bin = max(2.0, float(len(pts)) / (16.0 * 4.0))
    manifold_coverage = float((counts16 >= min_bin).float().mean().item())
    emp_ang = torch.bincount(bins16, minlength=16).float() / float(len(pts))
    angular_tv = float(0.5 * (emp_ang - (1.0 / 16.0)).abs().sum().item())

    quads = (angles / (0.5 * math.pi)).long().clamp(0, 3)
    cur_quad_means = [
        float(dr[quads == q].mean().item()) if int((quads == q).sum().item()) > 0 else float(dr.mean().item())
        for q in range(4)
    ]
    hist = list(quadrant_history) if quadrant_history else [cur_quad_means]
    tail_hist = hist[-6:]
    ptp_per_q = [
        max(row[q] for row in tail_hist) - min(row[q] for row in tail_hist)
        for q in range(4)
    ]
    normal_harmonic_ptp = float(max(ptp_per_q))

    metrics = {
        "finite_fraction": 1.0,
        "normal_rms_tail": normal_rms_tail,
        "normal_harmonic_ptp": normal_harmonic_ptp,
        "critic_whitened_slope_p99": float(c_obs.get("critic_whitened_slope_p99", 999.0)),
        "critic_whitened_slope_med": float(c_obs.get("critic_whitened_slope_med", 0.0)),
        "critic_logit_gauge_abs": float(c_obs.get("critic_logit_gauge_abs", 999.0)),
        "critic_normal_grad_med": float(c_obs.get("critic_normal_grad_med", 0.0)),
        "critic_normal_grad_p99": float(c_obs.get("critic_normal_grad_p99", 0.0)),
        "manifold_mae": manifold_mae,
        "manifold_coverage": manifold_coverage,
        "angular_tv": angular_tv,
    }
    views = [{
        "kind": "scatter",
        "title": "Law 2.2: Codim-1 thin circle (R=1.5) & non-canceling normal dissipation",
        "target": ref[:512],
        "samples": pts[:512].clamp(-2.5, 2.5),
        "xlim": [-2.2, 2.2],
        "ylim": [-2.2, 2.2],
        "aspect": "equal",
        "xlabel": "x1",
        "ylabel": "x2",
        "caption": (
            f"rms={normal_rms_tail:.3f}, harm_ptp={normal_harmonic_ptp:.3f}, "
            f"slope_med={metrics['critic_whitened_slope_med']:.3f}, p99={metrics['critic_whitened_slope_p99']:.2f}."
        ),
    }]
    return _finalize_observation(task_id, metrics, views)


@torch.no_grad()
def _score_sprites_probe(
    task_id: str,
    samples: torch.Tensor,
    *,
    critic_obs: dict[str, float] | None = None,
    penalty_grad_cos_ror: float = 0.0,
    reference: torch.Tensor | None = None,
    title: str = "Law 2.1: 32x32 RGB sprites (ResNet+GN+ViT critic)",
) -> dict[str, Any]:
    templates = sprite_templates().float()
    ref = sample_sprites_target(64, torch.Generator().manual_seed(23001)) if reference is None else reference.detach().cpu().float()
    imgs = samples.detach().cpu().float()
    c_obs = critic_obs or {
        "critic_grad_finite": 0.0,
        "critic_whitened_slope_p99": 999.0,
        "critic_whitened_slope_med": 0.0,
        "critic_logit_gauge_abs": 999.0,
    }
    if imgs.ndim != 4 or tuple(imgs.shape[1:]) != (3, 32, 32) or len(imgs) == 0 or not torch.isfinite(imgs).all():
        ff = float(torch.isfinite(imgs).reshape(len(imgs), -1).all(dim=1).float().mean().item()) if imgs.ndim == 4 and len(imgs) else 0.0
        return _finalize_observation(
            task_id,
            {"finite_fraction": ff, "critic_grad_finite": 0.0, "critic_whitened_slope_p99": 999.0,
             "critic_whitened_slope_med": 0.0, "critic_logit_gauge_abs": 999.0,
             "penalty_grad_cos_ror": 0.0, "mode_coverage": 0.0, "sprite_hq": 0.0,
             "template_rmse": 9.9, "mass_tv": 1.0},
            [{
                "kind": "image",
                "title": title,
                "target": ref[:8],
                "samples": torch.zeros((8, 3, 32, 32), dtype=torch.float32),
                "row_labels": ["Target sprites", "Generated sprites"],
                "caption": "Nonfinite output fallback.",
            }],
        )
    flat_imgs = imgs.reshape(len(imgs), -1)
    flat_tpl = templates.reshape(4, -1)
    rmses = torch.cdist(flat_imgs, flat_tpl) / math.sqrt(float(flat_tpl.shape[1]))
    min_rmse, cls_idx = rmses.min(dim=1)
    hq_mask = min_rmse <= 0.16
    sprite_hq = float(hq_mask.float().mean().item())
    template_rmse = float(min_rmse.mean().item())
    counts_hq = torch.bincount(cls_idx[hq_mask], minlength=4).float()
    min_cnt = max(2.0, float(len(imgs)) / 16.0)
    mode_coverage = float((counts_hq >= min_cnt).float().mean().item())
    emp_w = torch.bincount(cls_idx, minlength=4).float() / float(len(imgs))
    mass_tv = float(0.5 * (emp_w - 0.25).abs().sum().item())
    metrics = {
        "finite_fraction": 1.0,
        "critic_grad_finite": float(c_obs.get("critic_grad_finite", 0.0)),
        "critic_whitened_slope_p99": float(c_obs.get("critic_whitened_slope_p99", 999.0)),
        "critic_whitened_slope_med": float(c_obs.get("critic_whitened_slope_med", 0.0)),
        "critic_logit_gauge_abs": float(c_obs.get("critic_logit_gauge_abs", 999.0)),
        "penalty_grad_cos_ror": float(penalty_grad_cos_ror),
        "mode_coverage": mode_coverage,
        "sprite_hq": sprite_hq,
        "template_rmse": template_rmse,
        "mass_tv": mass_tv,
    }
    views = [{
        "kind": "image",
        "title": title,
        "target": ref[:8].clamp(0.0, 1.0),
        "samples": imgs[:8].clamp(0.0, 1.0),
        "row_labels": ["Target sprites", "Generated sprites"],
        "caption": (
            f"hq={sprite_hq:.3f}, rmse={template_rmse:.3f}, cos_ror={penalty_grad_cos_ror:.3f}, "
            f"slope_p99={metrics['critic_whitened_slope_p99']:.2f}."
        ),
    }]
    return _finalize_observation(task_id, metrics, views)


@torch.no_grad()
def score_fl_law2_deriv_gn_vit_sprites_v3(
    samples: torch.Tensor,
    *,
    critic_obs: dict[str, float] | None = None,
    penalty_grad_cos_ror: float = 0.0,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    return _score_sprites_probe(
        "fl_law2_deriv_gn_vit_sprites_v3",
        samples,
        critic_obs=critic_obs,
        penalty_grad_cos_ror=penalty_grad_cos_ror,
        reference=reference,
        title="Law 2.1: 32x32 RGB sprites (ResNet+GN+ViT critic slope & gauge)",
    )


@torch.no_grad()
def score_fl_law2_deriv_smooth_vit(
    samples: torch.Tensor,
    *,
    critic_obs: dict[str, float] | None = None,
    penalty_grad_cos_ror: float = 0.0,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    return _score_sprites_probe(
        "fl_law2_deriv_smooth_vit",
        samples,
        critic_obs=critic_obs,
        penalty_grad_cos_ror=penalty_grad_cos_ror,
        reference=reference,
        title="Law 2.3: 32x32 RGB sprites (Smooth SiLU ResNet+GN+ViT mixed-AD)",
    )


@torch.no_grad()
def score_fl_law3_metric_orphan_d32_v3(
    samples: torch.Tensor,
    *,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "fl_law3_metric_orphan_d32_v3"
    geom = _orphan32_geom()
    pts = samples.detach().cpu().float()
    ref = sample_orphan32_target(2048, torch.Generator().manual_seed(32032)) if reference is None else reference.detach().cpu().float()
    ref_2d = ref @ geom["Q_int"]
    if pts.ndim != 2 or pts.shape[1] != _ORPHAN32_DIM or len(pts) == 0 or not torch.isfinite(pts).all():
        ff = float(torch.isfinite(pts).all(dim=-1).float().mean().item()) if pts.ndim == 2 and len(pts) else 0.0
        return _finalize_observation(
            task_id,
            {"finite_fraction": ff, "modes": 0, "orphan_recall": 0.0, "precision": 0.0,
             "mass_tv": 1.0, "core_scale_ratio_err": 9.9},
            _make_fallback_scatter("Law 3.2: R^32 multi-scale + orphan 2D projection", ref_2d, lim=9.0),
        )
    u_rot = pts @ geom["Q"]
    centers32 = torch.zeros((5, _ORPHAN32_DIM), dtype=torch.float32)
    centers32[:, :2] = geom["centers_2d"]
    sigmas = geom["sigmas"]
    weights = geom["weights"]
    dists = torch.cdist(u_rot, centers32)
    # 32D Gaussian radius scales as sigma * sqrt(32); allow 1.75x typical radius.
    radii = sigmas * math.sqrt(float(_ORPHAN32_DIM)) * 1.75
    norm_d = dists / radii.unsqueeze(0)
    min_nd, idx = norm_d.min(dim=1)
    hq_mask = min_nd <= 1.0
    precision = float(hq_mask.float().mean().item())
    counts_hq = torch.bincount(idx[hq_mask], minlength=5).float()
    min_counts = (weights * len(pts) * 0.25).clamp_min(4.0)
    modes = int((counts_hq >= min_counts).sum().item())
    orphan_expected = float(weights[4].item() * len(pts))
    orphan_recall = float(min(1.0, counts_hq[4].item() / max(orphan_expected, 1.0)))
    emp_w = torch.bincount(idx, minlength=5).float() / float(len(pts))
    mass_tv = float(0.5 * (emp_w - weights).abs().sum().item())

    # Law 3.2 core width hierarchy (intrinsic 2D RMS vs declared sigmas [0.05..0.22]):
    u2 = u_rot[:, :2]
    scale_errs: list[float] = []
    for k in range(4):
        sel = u2[hq_mask & (idx == k)]
        if len(sel) < 12:
            scale_errs.append(1.0)
            continue
        centered = sel - sel.mean(dim=0, keepdim=True)
        emp_sig = float(centered.pow(2).mean().sqrt().item())
        scale_errs.append(abs(emp_sig / float(sigmas[k].item()) - 1.0))
    core_scale_ratio_err = float(sum(scale_errs) / 4.0)

    metrics = {
        "finite_fraction": 1.0,
        "modes": modes,
        "orphan_recall": orphan_recall,
        "precision": precision,
        "mass_tv": mass_tv,
        "core_scale_ratio_err": core_scale_ratio_err,
    }
    views = [{
        "kind": "scatter",
        "title": "Law 3.2: R^32 multi-scale cores + distant 8% orphan (canonical 2D plane)",
        "target": ref_2d[:600],
        "samples": u2[:600].clamp(-4.5, 9.5),
        "xlim": [-4.0, 9.0],
        "ylim": [-4.0, 4.0],
        "aspect": "equal",
        "xlabel": "u1",
        "ylabel": "u2",
        "caption": f"modes={modes}/5, orphan={orphan_recall:.2f}, prec={precision:.3f}, scale_err={core_scale_ratio_err:.3f}.",
    }]
    return _finalize_observation(task_id, metrics, views)


@torch.no_grad()
def score_fl_law1_chart_smooth_and_atomic(
    endpoint_samples: torch.Tensor,
    *,
    interp_samples: torch.Tensor | None = None,
    noisy_samples: torch.Tensor | None = None,
    saddle_bary_samples: torch.Tensor | None = None,
    ref_arc: torch.Tensor | None = None,
    ref_hex: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "fl_law1_chart_smooth_and_atomic"
    r_arc = sample_arc270_target(1024, torch.Generator().manual_seed(12001)) if ref_arc is None else ref_arc.detach().cpu().float()
    r_hex = sample_hex16_target(1024, torch.Generator().manual_seed(12002)) if ref_hex is None else ref_hex.detach().cpu().float()
    ep = endpoint_samples.detach().cpu().float()
    if (
        interp_samples is None
        or noisy_samples is None
        or saddle_bary_samples is None
        or ep.ndim != 2
        or ep.shape[1] != 2
        or len(ep) == 0
        or saddle_bary_samples.ndim != 2
        or saddle_bary_samples.shape[1] != 3
        or len(saddle_bary_samples) == 0
        or not torch.isfinite(ep).all()
        or not torch.isfinite(interp_samples).all()
        or not torch.isfinite(noisy_samples).all()
        or not torch.isfinite(saddle_bary_samples).all()
    ):
        return _finalize_observation(
            task_id,
            {"finite_fraction": 0.0, "endpoint_hq": 0.0, "interp_hq": 0.0,
             "interp_arc_bins": 0, "midpoint_novelty": 0.0, "saddle_bary_hq": 0.0,
             "noisy_atom_recall": 0.0, "noisy_mass_tv": 1.0},
            _make_fallback_scatter("Law 1.2: 270-deg arc endpoints & midpoints", r_arc, lim=3.0),
        )
    ip = interp_samples.detach().cpu().float()
    nx = noisy_samples.detach().cpu().float()
    sb = saddle_bary_samples.detach().cpu().float()

    def _on_arc(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rad = p.norm(dim=1)
        ang = torch.atan2(p[:, 1], p[:, 0]) % (2.0 * math.pi)
        valid = ((rad - _ARC_RADIUS).abs() <= 0.18) & (ang <= _ARC_SPAN + 0.09)
        return valid, ang

    ep_valid, ep_ang = _on_arc(ep)
    endpoint_hq = float(ep_valid.float().mean().item())
    ip_valid, ip_ang = _on_arc(ip)
    interp_hq = float(ip_valid.float().mean().item())
    all_ang = torch.cat((ep_ang[ep_valid], ip_ang[ip_valid]), dim=0).clamp(0.0, _ARC_SPAN - 1e-6)
    bins = (all_ang / (_ARC_SPAN / 32.0)).long().clamp(0, 31)
    interp_arc_bins = int((torch.bincount(bins, minlength=32) >= 1).sum().item()) if len(bins) else 0

    # Novelty: midpoints must not collapse directly onto discrete endpoint prototypes (normalized by sparse 12-code spacing).
    d_ep = torch.cdist(ip, ep[: min(len(ep), 256)]).min(dim=1).values
    expected_step = (_ARC_RADIUS * _ARC_SPAN) / 12.0
    midpoint_novelty = float((d_ep / max(expected_step, 1e-6)).median().item())

    # Arm C: 3D curved saddle simplex barycenter fidelity (matching interp_saddle_barycentric tol=0.10)
    saddle_err = _saddle_surface_errors(sb)
    saddle_bary_hq = float((saddle_err <= 0.10).float().mean().item())

    # Arm B: 16-atom noisy hexagonal codebook
    centers = _hex16_centers()
    d_hex = torch.cdist(nx, centers)
    min_d, idx = d_hex.min(dim=1)
    hq_hex = min_d <= (0.28 * _HEX16_SPACING)
    counts = torch.bincount(idx[hq_hex], minlength=16).float()
    min_cnt = max(2.0, float(len(nx)) / 64.0)
    noisy_atom_recall = float((counts >= min_cnt).float().mean().item())
    emp_w = torch.bincount(idx, minlength=16).float() / float(len(nx))
    noisy_mass_tv = float(0.5 * (emp_w - (1.0 / 16.0)).abs().sum().item())

    metrics = {
        "finite_fraction": 1.0,
        "endpoint_hq": endpoint_hq,
        "interp_hq": interp_hq,
        "interp_arc_bins": interp_arc_bins,
        "midpoint_novelty": midpoint_novelty,
        "saddle_bary_hq": saddle_bary_hq,
        "noisy_atom_recall": noisy_atom_recall,
        "noisy_mass_tv": noisy_mass_tv,
    }
    views = [
        {
            "kind": "scatter",
            "title": "Law 1.2 Arm A: 12-code 270-deg arc (k=3 chords, tol=0.18)",
            "target": r_arc[:512],
            "samples": ip[:512].clamp(-3.0, 3.0),
            "xlim": [-2.8, 2.8],
            "ylim": [-2.8, 2.8],
            "aspect": "equal",
            "xlabel": "x1",
            "ylabel": "x2",
            "caption": f"ep={endpoint_hq:.2f}, ip={interp_hq:.2f}, bins={interp_arc_bins}/32, nov={midpoint_novelty:.2f}, saddle={saddle_bary_hq:.2f}.",
        },
        {
            "kind": "scatter",
            "title": "Law 1.2 Arm B: 16-atom noisy hex codebook (sigma/Delta=0.03)",
            "target": r_hex[:512],
            "samples": nx[:512].clamp(-3.0, 3.0),
            "xlim": [-2.5, 2.5],
            "ylim": [-2.5, 2.5],
            "aspect": "equal",
            "xlabel": "x1",
            "ylabel": "x2",
            "caption": f"atom_recall={noisy_atom_recall:.3f} (>=0.94), mass_tv={noisy_mass_tv:.3f} (<=0.14).",
        },
    ]
    return _finalize_observation(task_id, metrics, views)


def _eval_cond_fiber_tail_metrics(
    cond_samples: torch.Tensor,
    cond_contexts: torch.Tensor,
    cond_strata: torch.Tensor,
) -> tuple[float, float, float, torch.Tensor]:
    fp = _fiber_params()
    y_gen = cond_samples.detach().cpu().float()
    c_ctx = cond_contexts.detach().cpu().float()
    strata = cond_strata.detach().cpu().long()

    tail_mask = c_ctx.norm(dim=1) >= (_FIBER_TAIL_RADIUS - 1e-4)
    mean_errs: list[float] = []
    eig_mins: list[float] = []
    eig_maxs: list[float] = []
    for s in range(_FIBER_STRATA):
        sel = tail_mask & (strata == s)
        if int(sel.sum().item()) < 8:
            mean_errs.append(9.9)
            eig_mins.append(0.0)
            eig_maxs.append(99.0)
            continue
        y_s = y_gen[sel]
        c_s = c_ctx[sel]
        true_mean = c_s @ fp["A"][s].T
        resid = y_s - true_mean
        mean_errs.append(float(resid.mean(dim=0).norm().item()))
        centered = resid - resid.mean(dim=0, keepdim=True)
        emp_cov = (centered.T @ centered) / float(len(resid))
        linv = torch.linalg.inv(fp["L"][s].double())
        whitened_cov = linv @ emp_cov.double() @ linv.T
        eigs = torch.linalg.eigvalsh(0.5 * (whitened_cov + whitened_cov.T))
        eig_mins.append(float(eigs[0].item()))
        eig_maxs.append(float(eigs[-1].item()))
    all_true_mean = torch.bmm(fp["A"][strata], c_ctx.unsqueeze(-1)).squeeze(-1)
    gen_resid = (y_gen - all_true_mean)[tail_mask]
    if len(gen_resid) == 0:
        gen_resid = y_gen[:64] - all_true_mean[:64]
    return float(max(mean_errs)), float(min(eig_mins)), float(max(eig_maxs)), gen_resid


def _eval_bigan_metrics(
    bigan_samples: torch.Tensor,
    bigan_recons: torch.Tensor,
    bigan_real: torch.Tensor,
) -> tuple[int, float, float]:
    bg_s = bigan_samples.detach().cpu().float()
    bg_r = bigan_recons.detach().cpu().float()
    bg_x = bigan_real.detach().cpu().float()
    centers = torch.tensor(_CORNERS_2D, dtype=torch.float32)
    d = torch.cdist(bg_s, centers)
    min_d, idx = d.min(dim=1)
    hq_mask = min_d <= (3.5 * _BIGAN4_SIGMA)
    bigan_hq = float(hq_mask.float().mean().item())
    counts = torch.bincount(idx[hq_mask], minlength=4)
    min_cnt = max(4, len(bg_s) // 32)
    bigan_modes = int((counts >= min_cnt).sum().item())
    bigan_recon_rmse = float((bg_r - bg_x).pow(2).sum(dim=1).mean().sqrt().item())
    return bigan_modes, bigan_hq, bigan_recon_rmse


@torch.no_grad()
def score_fl_law3_cond_fiber_tail(
    cond_samples: torch.Tensor,
    *,
    cond_contexts: torch.Tensor | None = None,
    cond_strata: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "fl_law3_cond_fiber_tail"
    ref_resid = torch.randn((256, 2), generator=torch.Generator().manual_seed(33009)) * 0.25
    if (
        cond_contexts is None
        or cond_strata is None
        or len(cond_samples) == 0
        or not torch.isfinite(cond_samples).all()
        or not torch.isfinite(cond_contexts).all()
    ):
        return _finalize_observation(
            task_id,
            {"finite_fraction": 0.0, "cond_tail_mean_err": 9.9, "cond_tail_eig_min": 0.0, "cond_tail_eig_max": 99.0},
            _make_fallback_scatter("Law 3.3a: Outer-5% conditional fiber residuals", ref_resid, lim=2.0),
        )
    mean_err, eig_min, eig_max, gen_resid = _eval_cond_fiber_tail_metrics(cond_samples, cond_contexts, cond_strata)
    metrics = {
        "finite_fraction": 1.0,
        "cond_tail_mean_err": mean_err,
        "cond_tail_eig_min": eig_min,
        "cond_tail_eig_max": eig_max,
    }
    views = [{
        "kind": "scatter",
        "title": "Law 3.3a: Outer-5% conditional fiber residuals (512/stratum)",
        "target": ref_resid[:256],
        "samples": gen_resid[:256].clamp(-2.5, 2.5),
        "xlim": [-1.5, 1.5],
        "ylim": [-1.5, 1.5],
        "aspect": "equal",
        "xlabel": "r1",
        "ylabel": "r2",
        "caption": f"tail_mean={mean_err:.3f}, eig=[{eig_min:.2f}, {eig_max:.2f}].",
    }]
    return _finalize_observation(task_id, metrics, views)


@torch.no_grad()
def score_fl_law3_bigan_continuous_inv(
    bigan_samples: torch.Tensor,
    *,
    bigan_recons: torch.Tensor | None = None,
    bigan_real: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "fl_law3_bigan_continuous_inv"
    ref_bigan = sample_bigan4_target(512, torch.Generator().manual_seed(33002))
    if (
        bigan_recons is None
        or bigan_real is None
        or len(bigan_samples) == 0
        or not torch.isfinite(bigan_samples).all()
        or not torch.isfinite(bigan_recons).all()
    ):
        return _finalize_observation(
            task_id,
            {"finite_fraction": 0.0, "bigan_modes": 0, "bigan_hq": 0.0, "bigan_recon_rmse": 9.9},
            _make_fallback_scatter("Law 3.3b: Continuous 4-mode BiGAN", ref_bigan, lim=3.0),
        )
    bigan_modes, bigan_hq, bigan_recon_rmse = _eval_bigan_metrics(bigan_samples, bigan_recons, bigan_real)
    bg_x = bigan_real.detach().cpu().float()
    bg_r = bigan_recons.detach().cpu().float()
    metrics = {
        "finite_fraction": 1.0,
        "bigan_modes": bigan_modes,
        "bigan_hq": bigan_hq,
        "bigan_recon_rmse": bigan_recon_rmse,
    }
    views = [{
        "kind": "scatter",
        "title": "Law 3.3b: Continuous BiGAN G(E(x)) round-trip vs target",
        "target": bg_x[:512],
        "samples": bg_r[:512].clamp(-3.0, 3.0),
        "xlim": [-2.8, 2.8],
        "ylim": [-2.8, 2.8],
        "aspect": "equal",
        "xlabel": "x1",
        "ylabel": "x2",
        "caption": f"modes={bigan_modes}/4, hq={bigan_hq:.3f}, recon_rmse={bigan_recon_rmse:.3f} (<=0.12).",
    }]
    return _finalize_observation(task_id, metrics, views)


@torch.no_grad()
def score_fl_law3_fiber_cond_and_bigan(
    cond_samples: torch.Tensor,
    *,
    cond_contexts: torch.Tensor | None = None,
    cond_strata: torch.Tensor | None = None,
    bigan_samples: torch.Tensor | None = None,
    bigan_recons: torch.Tensor | None = None,
    bigan_real: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "fl_law3_fiber_cond_and_bigan"
    ref_bigan = sample_bigan4_target(512, torch.Generator().manual_seed(33002))
    if (
        cond_contexts is None
        or cond_strata is None
        or bigan_samples is None
        or bigan_recons is None
        or bigan_real is None
        or not torch.isfinite(cond_samples).all()
        or not torch.isfinite(bigan_samples).all()
        or not torch.isfinite(bigan_recons).all()
    ):
        return _finalize_observation(
            task_id,
            {"finite_fraction": 0.0, "cond_tail_mean_err": 9.9, "cond_tail_eig_min": 0.0,
             "cond_tail_eig_max": 99.0, "bigan_modes": 0, "bigan_hq": 0.0, "bigan_recon_rmse": 9.9},
            _make_fallback_scatter("Law 3.3: Continuous 4-mode BiGAN", ref_bigan, lim=3.0),
        )
    cond_tail_mean_err, cond_tail_eig_min, cond_tail_eig_max, gen_resid = _eval_cond_fiber_tail_metrics(
        cond_samples, cond_contexts, cond_strata
    )
    bigan_modes, bigan_hq, bigan_recon_rmse = _eval_bigan_metrics(bigan_samples, bigan_recons, bigan_real)
    bg_x = bigan_real.detach().cpu().float()
    bg_r = bigan_recons.detach().cpu().float()
    ref_resid = torch.randn((min(512, len(cond_samples)), 2), generator=torch.Generator().manual_seed(33009)) * 0.25
    metrics = {
        "finite_fraction": 1.0,
        "cond_tail_mean_err": cond_tail_mean_err,
        "cond_tail_eig_min": cond_tail_eig_min,
        "cond_tail_eig_max": cond_tail_eig_max,
        "bigan_modes": bigan_modes,
        "bigan_hq": bigan_hq,
        "bigan_recon_rmse": bigan_recon_rmse,
    }
    views = [
        {
            "kind": "scatter",
            "title": "Law 3.3 Arm A: Outer-5% conditional fiber residuals",
            "target": ref_resid[:256],
            "samples": gen_resid[:256].clamp(-2.5, 2.5),
            "xlim": [-1.5, 1.5],
            "ylim": [-1.5, 1.5],
            "aspect": "equal",
            "xlabel": "r1",
            "ylabel": "r2",
            "caption": f"tail_mean={cond_tail_mean_err:.3f}, eig=[{cond_tail_eig_min:.2f}, {cond_tail_eig_max:.2f}].",
        },
        {
            "kind": "scatter",
            "title": "Law 3.3 Arm B: Continuous BiGAN G(E(x)) round-trip vs target",
            "target": bg_x[:512],
            "samples": bg_r[:512].clamp(-3.0, 3.0),
            "xlim": [-2.8, 2.8],
            "ylim": [-2.8, 2.8],
            "aspect": "equal",
            "xlabel": "x1",
            "ylabel": "x2",
            "caption": f"modes={bigan_modes}/4, hq={bigan_hq:.3f}, recon_rmse={bigan_recon_rmse:.3f} (<=0.12).",
        },
    ]
    return _finalize_observation(task_id, metrics, views)


# ---------------------------------------------------------------------------
# Oracle PASS + Destructive Negative Controls (Zero Global RNG Touch)
# ---------------------------------------------------------------------------

def oracle_controls() -> dict[str, dict[str, Any]]:
    g = torch.Generator(device="cpu").manual_seed(912301)
    out: dict[str, dict[str, Any]] = {}

    def _rec(name: str, res: dict[str, Any], expected: bool) -> None:
        out[name] = {
            "expected_pass": expected,
            "passed": bool(res["passed"]),
            "min_margin": float(res["min_margin"]),
            "failed_bounds": list(res["failed_bounds"]),
        }

    # 1. fl_law3_obs_indep_mask_v2
    ora_obs = sample_obs8_complete(2048, g)
    _rec("fl_law3_obs_oracle_pass", score_fl_law3_obs_indep_mask_v2(ora_obs), True)
    _rec("fl_law3_obs_half_shrink_fail", score_fl_law3_obs_indep_mask_v2(0.50 * ora_obs), False)
    _rec("fl_law3_obs_offplane_fail", score_fl_law3_obs_indep_mask_v2(ora_obs + 0.5 * torch.randn(ora_obs.shape, generator=g)), False)
    bad_nan = ora_obs.clone()
    bad_nan[0, 0] = float("nan")
    _rec("fl_law3_obs_nan_fail", score_fl_law3_obs_indep_mask_v2(bad_nan), False)

    # 2. fl_law3_metric_intrinsic_d64_v2
    ora_64 = sample_int64_target(4096, g)
    _rec("fl_law3_int64_oracle_pass", score_fl_law3_metric_intrinsic_d64_v2(ora_64), True)
    geom64 = _int64_geom()
    u64 = ora_64 @ geom64["Q_int"]
    no_orphan = ora_64[(u64[:, 0] < 3.5)]
    _rec("fl_law3_int64_no_orphan_fail", score_fl_law3_metric_intrinsic_d64_v2(no_orphan), False)
    collapsed64 = torch.zeros_like(ora_64)
    _rec("fl_law3_int64_collapsed_fail", score_fl_law3_metric_intrinsic_d64_v2(collapsed64), False)

    # 3. fl_law2_dissip_codim1_v2
    ora_c = sample_codim1_target(2048, g)
    good_c = {"critic_whitened_slope_p99": 1.2, "critic_whitened_slope_med": 0.4, "critic_logit_gauge_abs": 0.1}
    _rec("fl_law2_codim1_oracle_pass", score_fl_law2_dissip_codim1_v2(ora_c, quadrant_history=[[0.0, 0.0, 0.0, 0.0]] * 6, critic_obs=good_c), True)
    dead_c = {"critic_whitened_slope_p99": 0.0, "critic_whitened_slope_med": 0.0, "critic_logit_gauge_abs": 0.0}
    _rec("fl_law2_codim1_dead_critic_fail", score_fl_law2_dissip_codim1_v2(ora_c, quadrant_history=[[0.0, 0.0, 0.0, 0.0]] * 6, critic_obs=dead_c), False)
    quad_orbit = [[0.15, -0.15, 0.15, -0.15], [-0.15, 0.15, -0.15, 0.15]] * 3
    _rec("fl_law2_codim1_quadrupole_orbit_fail", score_fl_law2_dissip_codim1_v2(ora_c, quadrant_history=quad_orbit, critic_obs=good_c), False)

    # 4. fl_law2_deriv_gn_vit_sprites_v3 (Law 2.1 slope/gauge) & fl_law2_deriv_smooth_vit (Law 2.3 mixed-AD)
    ora_sp = sample_sprites_target(256, g)
    good_sp = {"critic_grad_finite": 1.0, "critic_whitened_slope_p99": 1.4, "critic_whitened_slope_med": 0.3, "critic_logit_gauge_abs": 0.1}
    _rec("fl_law2_sprites_oracle_pass", score_fl_law2_deriv_gn_vit_sprites_v3(ora_sp, critic_obs=good_sp, penalty_grad_cos_ror=0.98), True)
    _rec("fl_law2_sprites_exploding_slope_fail", score_fl_law2_deriv_gn_vit_sprites_v3(ora_sp, critic_obs={**good_sp, "critic_whitened_slope_p99": 12.0}, penalty_grad_cos_ror=0.98), False)
    _rec("fl_law2_sprites_dead_slope_fail", score_fl_law2_deriv_gn_vit_sprites_v3(ora_sp, critic_obs={**good_sp, "critic_whitened_slope_med": 0.0}, penalty_grad_cos_ror=0.98), False)
    _rec("fl_law2_smooth_vit_oracle_pass", score_fl_law2_deriv_smooth_vit(ora_sp, critic_obs=good_sp, penalty_grad_cos_ror=0.98), True)
    _rec("fl_law2_smooth_vit_bad_ad_fail", score_fl_law2_deriv_smooth_vit(ora_sp, critic_obs=good_sp, penalty_grad_cos_ror=0.20), False)
    _rec("fl_law2_smooth_vit_dead_slope_fail", score_fl_law2_deriv_smooth_vit(ora_sp, critic_obs={**good_sp, "critic_whitened_slope_med": 0.0}, penalty_grad_cos_ror=0.98), False)

    # 5. fl_law3_metric_orphan_d32_v3
    ora_32 = sample_orphan32_target(6144, g)
    _rec("fl_law3_orphan32_oracle_pass", score_fl_law3_metric_orphan_d32_v3(ora_32), True)
    geom32 = _orphan32_geom()
    u32 = ora_32 @ geom32["Q_int"]
    _rec("fl_law3_orphan32_no_orphan_fail", score_fl_law3_metric_orphan_d32_v3(ora_32[u32[:, 0] < 4.0]), False)
    _rec("fl_law3_orphan32_collapsed_fail", score_fl_law3_metric_orphan_d32_v3(torch.zeros_like(ora_32)), False)

    # 6. fl_law1_chart_smooth_and_atomic (12-code arc + 3D saddle + 16-atom hex)
    ang_ep = torch.linspace(0.05, _ARC_SPAN - 0.05, 12)
    ep_ora = torch.stack((_ARC_RADIUS * ang_ep.cos(), _ARC_RADIUS * ang_ep.sin()), dim=1)
    ang_mid = torch.linspace(0.02, _ARC_SPAN - 0.02, 512)
    ip_ora = torch.stack((_ARC_RADIUS * ang_mid.cos(), _ARC_RADIUS * ang_mid.sin()), dim=1)
    hex_ora = sample_hex16_target(1024, g)
    sx = torch.rand((256,), generator=g) * 2.0 - 1.0
    sy = torch.rand((256,), generator=g) * 2.0 - 1.0
    saddle_ora = torch.stack((sx, sy, saddle_height(sx, sy)), dim=1)
    _rec(
        "fl_law1_chart_oracle_pass",
        score_fl_law1_chart_smooth_and_atomic(ep_ora, interp_samples=ip_ora, noisy_samples=hex_ora, saddle_bary_samples=saddle_ora),
        True,
    )
    # Straight chord ghosting through origin
    _rec(
        "fl_law1_chart_chord_ghost_fail",
        score_fl_law1_chart_smooth_and_atomic(ep_ora, interp_samples=torch.zeros_like(ip_ora), noisy_samples=hex_ora, saddle_bary_samples=saddle_ora),
        False,
    )
    # Snapping midpoints directly onto discrete endpoints (zero novelty)
    snapped = ep_ora[torch.randint(0, 12, (512,), generator=g)]
    _rec(
        "fl_law1_chart_snapped_fail",
        score_fl_law1_chart_smooth_and_atomic(ep_ora, interp_samples=snapped, noisy_samples=hex_ora, saddle_bary_samples=saddle_ora),
        False,
    )
    # Flat-plane 3D saddle collapse (w == 0 instead of curved sheet -> FAIL!)
    flat_saddle = torch.stack((sx, sy, torch.zeros_like(sx)), dim=1)
    _rec(
        "fl_law1_chart_flat_saddle_fail",
        score_fl_law1_chart_smooth_and_atomic(ep_ora, interp_samples=ip_ora, noisy_samples=hex_ora, saddle_bary_samples=flat_saddle),
        False,
    )

    # 7. fl_law3_fiber_cond_and_bigan (legacy v3) + standalone fl_law3_cond_fiber_tail & fl_law3_bigan_continuous_inv
    y_f, c_f, s_f = sample_fiber_tail_batch(512, g)
    bg_x = sample_bigan4_target(1024, g)
    bg_r = bg_x + 0.03 * torch.randn(bg_x.shape, generator=g)
    _rec(
        "fl_law3_fiber_oracle_pass",
        score_fl_law3_fiber_cond_and_bigan(y_f, cond_contexts=c_f, cond_strata=s_f, bigan_samples=bg_x, bigan_recons=bg_r, bigan_real=bg_x),
        True,
    )
    _rec(
        "fl_law3_fiber_inflated_cov_fail",
        score_fl_law3_fiber_cond_and_bigan(y_f + 0.9 * torch.randn(y_f.shape, generator=g), cond_contexts=c_f, cond_strata=s_f, bigan_samples=bg_x, bigan_recons=bg_r, bigan_real=bg_x),
        False,
    )
    centers4 = torch.tensor(_CORNERS_2D, dtype=torch.float32)
    snapped_r = centers4[torch.cdist(bg_x, centers4).argmin(dim=1)]
    _rec(
        "fl_law3_fiber_bigan_snap_fail",
        score_fl_law3_fiber_cond_and_bigan(y_f, cond_contexts=c_f, cond_strata=s_f, bigan_samples=bg_x, bigan_recons=snapped_r, bigan_real=bg_x),
        False,
    )
    _rec(
        "fl_law3_cond_fiber_tail_oracle_pass",
        score_fl_law3_cond_fiber_tail(y_f, cond_contexts=c_f, cond_strata=s_f),
        True,
    )
    _rec(
        "fl_law3_cond_fiber_tail_inflated_cov_fail",
        score_fl_law3_cond_fiber_tail(y_f + 0.9 * torch.randn(y_f.shape, generator=g), cond_contexts=c_f, cond_strata=s_f),
        False,
    )
    _rec(
        "fl_law3_bigan_inv_oracle_pass",
        score_fl_law3_bigan_continuous_inv(bg_x, bigan_recons=bg_r, bigan_real=bg_x),
        True,
    )
    _rec(
        "fl_law3_bigan_inv_snap_fail",
        score_fl_law3_bigan_continuous_inv(bg_x, bigan_recons=snapped_r, bigan_real=bg_x),
        False,
    )
    return out


# ---------------------------------------------------------------------------
# Public-API Fixtures (GANTrainer + Audited Paired Twins + Public Components)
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


def _make_prior_from_spec(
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
) -> GANTrainer:
    if components is not None and aux_name is None:
        return components.build_trainer(g_mod, d_mod, initialize=True, max_steps=limit)
    if components is not None and aux_name is not None:
        components.initialize(g_mod, component=f"{aux_name}_generator")
        components.initialize(d_mod, component=f"{aux_name}_discriminator")
        prior = _make_prior_from_spec(recipe, prior_spec, device=device, seed=seed, tag=tag, components=components, aux_name=aux_name)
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
    prior = _make_prior_from_spec(recipe, prior_spec, device=device, seed=seed, tag=tag)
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


_PUBLIC_COMPONENT_TASKS = frozenset({
    "fl_law3_fiber_cond_and_bigan",
    "fl_law3_cond_fiber_tail",
    "fl_law3_bigan_continuous_inv",
})


class AlignedLaws123Fixture:
    """Public-API GANTrainer fixture for Aligned Laws 1-3 tasks (single, paired, and tri-arm)."""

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
        if task_id not in SPECS or task_id in _PUBLIC_COMPONENT_TASKS:
            raise ValueError(f"unsupported GANTrainer aligned_laws_123 task: {task_id!r}")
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
        self.api_components = [
            "particlegan.Recipe",
            "particlegan.init.deterministic_orthogonal_",
            "particlegan.GANTrainer",
        ]
        self._quadrant_history: list[list[float]] = []

        with construction_rng(self.seed, self.device):
            g_mod, d_mod = self._build_primary_models()
            self.trainer = _make_trainer_for_arm(
                self.recipe, g_mod, d_mod, self.spec["prior"],
                device=self.device, seed=self.seed, limit=self.limit, tag=task_id, components=components,
            )
            if task_id == "fl_law1_chart_smooth_and_atomic":
                aux_p = self.spec["aux_prior"]
                aux_recipe = self.recipe.replace(
                    num_particles=int(aux_p["num_particles"]),
                    z_dim=int(aux_p["z_dim"]),
                    batch_size=int(aux_p["batch_size"]),
                    prior_kind="mog",
                    sigma_rel=float(aux_p["sigma"]),
                    standardize=bool(aux_p["standardize"]),
                )
                g_hex = SimpleMLPGenerator(z_dim=int(aux_p["z_dim"]), hidden_dim=64, n_hidden=3, out_dim=2).to(self.device)
                d_hex = SimpleMLPDiscriminator(in_dim=2, hidden_dim=64, n_hidden=3, fourier=2).to(self.device)
                self.aux_trainers["noisy_atomic"] = _make_trainer_for_arm(
                    aux_recipe, g_hex, d_hex, aux_p,
                    device=self.device, seed=self.seed, limit=self.limit,
                    tag=f"{task_id}:noisy_atomic", components=components, aux_name="noisy_atomic",
                )
                sad_p = self.spec["saddle_prior"]
                sad_recipe = self.recipe.replace(
                    num_particles=int(sad_p["num_particles"]),
                    z_dim=int(sad_p["z_dim"]),
                    batch_size=int(sad_p["batch_size"]),
                    prior_kind="particles",
                    sigma_rel=0.0,
                    standardize=False,
                )
                g_sad = SimpleMLPGenerator(z_dim=int(sad_p["z_dim"]), hidden_dim=64, n_hidden=2, out_dim=3).to(self.device)
                d_sad = SimpleMLPDiscriminator(in_dim=3, hidden_dim=64, n_hidden=2, fourier=2).to(self.device)
                self.aux_trainers["saddle_bary"] = _make_trainer_for_arm(
                    sad_recipe, g_sad, d_sad, sad_p,
                    device=self.device, seed=self.seed, limit=self.limit,
                    tag=f"{task_id}:saddle_bary", components=components, aux_name="saddle_bary",
                )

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
        self.saddle_data_rng = (
            components.streams.generator("data", component="saddle_target", purpose="training", device="cpu")
            if components is not None
            else torch.Generator(device="cpu").manual_seed(_seed_int(f"{task_id}:saddle_data", self.seed))
        )
        self.mask_rng = (
            components.streams.generator("data", component="fake_mask", purpose="training", device="cpu")
            if components is not None
            else torch.Generator(device="cpu").manual_seed(_seed_int(f"{task_id}:mask", self.seed))
        )
        self._batch_sequence_sha256 = hashlib.sha256(f"{VERSION}:{task_id}".encode("utf-8")).hexdigest()

    def _build_primary_models(self) -> tuple[nn.Module, nn.Module]:
        t = self.task_id
        if t == "fl_law3_obs_indep_mask_v2":
            raw_g = SimpleMLPGenerator(z_dim=4, hidden_dim=64, n_hidden=2, out_dim=_OBS8_DIM)
            g_mod: nn.Module = ObservationMaskGenerator(raw_g, obs_dim=_OBS8_DIM).to(self.device)
            d_mod: nn.Module = SimpleMLPDiscriminator(in_dim=2 * _OBS8_DIM, hidden_dim=64, n_hidden=2, fourier=0).to(self.device)
            return g_mod, d_mod
        if t == "fl_law3_metric_intrinsic_d64_v2":
            return (
                SimpleMLPGenerator(z_dim=8, hidden_dim=128, n_hidden=3, out_dim=_INT64_AMB_DIM).to(self.device),
                SimpleMLPDiscriminator(in_dim=_INT64_AMB_DIM, hidden_dim=128, n_hidden=3, fourier=0).to(self.device),
            )
        if t == "fl_law2_dissip_codim1_v2":
            return (
                SmoothSiLUGenerator(z_dim=2, hidden_dim=64, n_hidden=2, out_dim=2).to(self.device),
                SmoothSiLUCritic(in_dim=2, hidden_dim=64, n_hidden=2).to(self.device),
            )
        if t == "fl_law2_deriv_gn_vit_sprites_v3":
            return (
                CompactSpriteGenerator(z_dim=8, base_ch=32, out_ch=3).to(self.device),
                ResNetGroupNormViTCritic(in_ch=3, base_ch=16, vit_dim=32, vit_heads=4).to(self.device),
            )
        if t == "fl_law2_deriv_smooth_vit":
            return (
                CompactSpriteGenerator(z_dim=8, base_ch=32, out_ch=3).to(self.device),
                SmoothResNetGroupNormViTCritic(in_ch=3, base_ch=16, vit_dim=32, vit_heads=4).to(self.device),
            )
        if t == "fl_law3_metric_orphan_d32_v3":
            return (
                SimpleMLPGenerator(z_dim=32, hidden_dim=192, n_hidden=3, out_dim=_ORPHAN32_DIM).to(self.device),
                SimpleMLPDiscriminator(in_dim=_ORPHAN32_DIM, hidden_dim=192, n_hidden=3, fourier=0).to(self.device),
            )
        if t == "fl_law1_chart_smooth_and_atomic":
            return (
                SimpleMLPGenerator(z_dim=2, hidden_dim=64, n_hidden=3, out_dim=2).to(self.device),
                SimpleMLPDiscriminator(in_dim=2, hidden_dim=64, n_hidden=3, fourier=2).to(self.device),
            )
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

    def step(self) -> dict[str, Any]:
        bs = int(self.recipe.batch_size)
        t = self.task_id
        if t == "fl_law3_obs_indep_mask_v2":
            x_real = sample_obs8_complete(bs, self.data_rng)
            m_real = sample_obs8_masks(bs, self.data_rng)
            m_fake = sample_obs8_masks(bs, self.mask_rng)
            real_obs = torch.cat((x_real * m_real, m_real), dim=-1)
            self._hash_batch(real_obs, m_fake)
            assert isinstance(self.trainer.G, ObservationMaskGenerator)
            self.trainer.G.set_active_mask(m_fake.to(self.device))
            try:
                return self.trainer.step(real_obs.to(self.device))
            finally:
                self.trainer.G.set_active_mask(None)

        if t == "fl_law3_metric_intrinsic_d64_v2":
            real = sample_int64_target(bs, self.data_rng)
        elif t == "fl_law2_dissip_codim1_v2":
            real = sample_codim1_target(bs, self.data_rng)
        elif t in ("fl_law2_deriv_gn_vit_sprites_v3", "fl_law2_deriv_smooth_vit"):
            real = sample_sprites_target(bs, self.data_rng)
        elif t == "fl_law3_metric_orphan_d32_v3":
            real = sample_orphan32_target(bs, self.data_rng)
        elif t == "fl_law1_chart_smooth_and_atomic":
            real = sample_arc270_target(bs, self.data_rng)
            real_hex = sample_hex16_target(int(self.spec["aux_prior"]["batch_size"]), self.aux_data_rng)
            real_sad = sample_saddle_target(int(self.spec["saddle_prior"]["batch_size"]), self.saddle_data_rng, device="cpu")
            self._hash_batch(real, real_hex, real_sad)
            out_a = self.trainer.step(real.to(self.device))
            out_b = self.aux_trainers["noisy_atomic"].step(real_hex.to(self.device))
            out_c = self.aux_trainers["saddle_bary"].step(real_sad.to(self.device))
            return {
                **out_a,
                "aux_loss_d": out_b.get("loss_d", 0.0),
                "aux_loss_g": out_b.get("loss_g", 0.0),
                "saddle_loss_g": out_c.get("loss_g", 0.0),
            }
        else:
            raise ValueError(f"unsupported task {t!r}")

        self._hash_batch(real)
        out = self.trainer.step(real.to(self.device))
        if t == "fl_law2_dissip_codim1_v2":
            # Record lightweight quadrant mean radial error every ~50 steps without touching global RNG.
            step_n = int(self.trainer.completed_steps)
            cadence = max(1, self.limit // max(1, int(self.spec["observations"])))
            if step_n % cadence == 0 or step_n == self.limit:
                ev_g = torch.Generator(device=self.device).manual_seed(_seed_int(f"qhist:{step_n}", self.seed))
                with torch.no_grad():
                    pts = self.trainer.sample(512, output_noise=False, generator=ev_g).detach().cpu().float()
                if torch.isfinite(pts).all():
                    r = pts.norm(dim=1) - _CODIM1_RADIUS
                    ang = torch.atan2(pts[:, 1], pts[:, 0]) % (2.0 * math.pi)
                    quads = (ang / (0.5 * math.pi)).long().clamp(0, 3)
                    qmeans = [
                        float(r[quads == q].mean().item()) if int((quads == q).sum().item()) > 0 else float(r.mean().item())
                        for q in range(4)
                    ]
                    self._quadrant_history.append(qmeans)
                    if len(self._quadrant_history) > 12:
                        self._quadrant_history = self._quadrant_history[-12:]
        return out

    def observe(self, *, n: int | None = None, seed: int | None = None) -> dict[str, Any]:
        eval_n = int(self.spec["eval_samples"] if n is None else n)
        eval_seed = self.seed + 10000 if seed is None else int(seed)
        eval_gen = torch.Generator(device=self.device).manual_seed(_seed_int(f"{self.task_id}:eval:z", eval_seed))
        ref_gen = torch.Generator(device="cpu").manual_seed(_seed_int(f"{self.task_id}:eval:ref", eval_seed))
        t = self.task_id

        if t == "fl_law3_obs_indep_mask_v2":
            assert isinstance(self.trainer.G, ObservationMaskGenerator)
            was_tr = self.trainer.G.training
            self.trainer.G.eval()
            try:
                with torch.no_grad():
                    z, _ = self.trainer.prior.sample(eval_n, generator=eval_gen, noise_generator=eval_gen)
                    samples = self.trainer.G.raw_forward(z)
            finally:
                self.trainer.G.train(was_tr)
            ref = sample_obs8_complete(min(eval_n, 1024), ref_gen)
            return score_fl_law3_obs_indep_mask_v2(samples, reference=ref)

        if t == "fl_law3_metric_intrinsic_d64_v2":
            with torch.no_grad():
                samples = self.trainer.sample(eval_n, output_noise=False, generator=eval_gen)
            ref = sample_int64_target(min(eval_n, 2048), ref_gen)
            return score_fl_law3_metric_intrinsic_d64_v2(samples, reference=ref)

        if t == "fl_law2_dissip_codim1_v2":
            with torch.no_grad():
                samples = self.trainer.sample(eval_n, output_noise=False, generator=eval_gen)
            ref = sample_codim1_target(min(eval_n, 1024), ref_gen)
            x_ref = ref[:128].to(self.device)
            c_obs = {
                **_public_critic_observables(self.trainer.D, x_ref, samples[:128].to(self.device)),
                **_public_circle_normal_critic_observables(self.trainer.D, x_ref),
            }
            return score_fl_law2_dissip_codim1_v2(
                samples, quadrant_history=self._quadrant_history, critic_obs=c_obs, reference=ref,
            )

        if t in ("fl_law2_deriv_gn_vit_sprites_v3", "fl_law2_deriv_smooth_vit"):
            with torch.no_grad():
                samples = self.trainer.sample(eval_n, output_noise=False, generator=eval_gen)
            ref = sample_sprites_target(min(eval_n, 64), ref_gen)
            xr = ref[:16].to(self.device)
            xf = samples[:16].to(self.device)
            c_obs = _public_critic_observables(self.trainer.D, xr, xf)
            cos_ror = _penalty_grad_cos_ror_probe(
                self.trainer.D, self.trainer.penalty, xr, xf, seed=_seed_int("ror_probe", eval_seed), num_probes=32
            )
            scorer = (
                score_fl_law2_deriv_smooth_vit
                if t == "fl_law2_deriv_smooth_vit"
                else score_fl_law2_deriv_gn_vit_sprites_v3
            )
            return scorer(
                samples, critic_obs=c_obs, penalty_grad_cos_ror=cos_ror, reference=ref,
            )

        if t == "fl_law3_metric_orphan_d32_v3":
            with torch.no_grad():
                samples = self.trainer.sample(eval_n, output_noise=False, generator=eval_gen)
            ref = sample_orphan32_target(min(eval_n, 2048), ref_gen)
            return score_fl_law3_metric_orphan_d32_v3(samples, reference=ref)

        if t == "fl_law1_chart_smooth_and_atomic":
            was_tr = self.trainer.G.training
            sad_tr = self.aux_trainers["saddle_bary"].G.training
            self.trainer.G.eval()
            self.aux_trainers["saddle_bary"].G.eval()
            try:
                with torch.no_grad():
                    base_p = unwrap_prior(self.trainer.prior)
                    z_codes = base_p.z.detach().to(self.device)
                    ep_samples = self.trainer.G(z_codes)
                    # Build unseen k=3 undirected nearest-neighbor latent chords matching interp_sparse_arc.
                    edges = knn_edges(z_codes.detach(), 3)
                    mids = [
                        (1.0 - alpha) * z_codes[i] + alpha * z_codes[j]
                        for i, j in edges
                        for alpha in (0.25, 0.50, 0.75)
                    ]
                    z_mid = torch.stack(mids, dim=0)
                    ip_samples = self.trainer.G(z_mid)

                    sad_p = unwrap_prior(self.aux_trainers["saddle_bary"].prior)
                    z_sad = sad_p.z.detach().to(self.device)
                    tris = knn_triangles(z_sad.detach(), 4, min_interior_ratio=0.15)
                    bary_codes = torch.stack(
                        [(z_sad[i] + z_sad[j] + z_sad[m]) / 3.0 for i, j, m in tris],
                        dim=0,
                    )
                    saddle_bary_samples = self.aux_trainers["saddle_bary"].G(bary_codes)
            finally:
                self.trainer.G.train(was_tr)
                self.aux_trainers["saddle_bary"].G.train(sad_tr)
            aux_eval_gen = torch.Generator(device=self.device).manual_seed(_seed_int("hex16:eval:z", eval_seed))
            with torch.no_grad():
                hex_samples = self.aux_trainers["noisy_atomic"].sample(eval_n, output_noise=False, generator=aux_eval_gen)
            ref_arc = sample_arc270_target(min(eval_n, 1024), ref_gen)
            ref_hex = sample_hex16_target(min(eval_n, 1024), ref_gen)
            return score_fl_law1_chart_smooth_and_atomic(
                ep_samples,
                interp_samples=ip_samples,
                noisy_samples=hex_samples,
                saddle_bary_samples=saddle_bary_samples,
                ref_arc=ref_arc,
                ref_hex=ref_hex,
            )

        raise ValueError(f"unsupported task {t!r}")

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
            "saddle_data_rng": self.saddle_data_rng.get_state().clone(),
            "mask_rng": self.mask_rng.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
            "quadrant_history": deepcopy(self._quadrant_history),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("schema_version") != 2 or state.get("task_id") != self.task_id:
            raise ValueError(f"incompatible aligned_laws_123 checkpoint for {self.task_id!r}")
        if state.get("recipe_signature") != self.recipe.to_dict():
            raise ValueError("aligned_laws_123 checkpoint recipe mismatch")
        self.seed = int(state["seed"])
        self.trainer.load_state_dict(state["trainer"])
        for k, tr in self.aux_trainers.items():
            tr.load_state_dict(state["aux_trainers"][k])
        self.data_rng.set_state(state["data_rng"].clone())
        self.aux_data_rng.set_state(state["aux_data_rng"].clone())
        self.saddle_data_rng.set_state(state["saddle_data_rng"].clone())
        self.mask_rng.set_state(state["mask_rng"].clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])
        self._quadrant_history = deepcopy(state.get("quadrant_history", []))


class _PublicComponentsArm:
    """Self-contained public-components arm (Recipe + UpdatePolicy + InputNoise) for conditional / BiGAN tasks."""

    def __init__(
        self,
        *,
        recipe: Recipe,
        G: nn.Module,
        D: nn.Module,
        prior: nn.Module,
        encoder: nn.Module | None,
        device: torch.device,
        seed: int,
        limit: int,
        tag: str,
        components: Any = None,
        arm_prefix: str = "",
    ) -> None:
        self.recipe = recipe
        self.G = G
        self.D = D
        self.prior = prior
        self.E = encoder
        self.device = device
        self.limit = int(limit)

        ema_critic = (
            None
            if recipe.effective_critic_formulation in _NO_EMA_FORMULATIONS
            else deepcopy(D)
        )
        self.opt_g, self.opt_d = recipe.make_optimizers(
            G,
            D,
            prior,
            encoder=encoder,
            ema_critic=ema_critic,
            separate_encoder_groups=(encoder is not None),
        )
        self.loss = recipe.make_loss()
        self.regularizer = recipe.make_prior_regularizer(prior=prior, reference=prior)
        self.penalty = recipe.make_critic_penalty(self.opt_d, collect_stats=True)
        self.transport = recipe.make_transport() if hasattr(recipe, "make_transport") else None
        bind_formulation_records(recipe, self.opt_d, self.loss, self.regularizer, generator=G)

        def _stream(family: str, comp: str, purpose: str) -> torch.Generator:
            if components is not None:
                c_name = f"{arm_prefix}_{comp}" if arm_prefix else comp
                return components.streams.generator(family, component=c_name, purpose=purpose)
            return torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:{family}:{comp}:{purpose}", seed))

        policy_streams = {
            "latent_generator": _stream("prior", "latent", "indices"),
            "penalty_generator": _stream("noise", "penalty", "training"),
            "eval_generator": _stream("eval", "sampler", "samples"),
            "noise_generator": _stream("noise", "generator", "output"),
        }
        self.policy = UpdatePolicy(
            recipe,
            G,
            D,
            prior=prior,
            encoder=encoder,
            generator_optimizer=self.opt_g,
            critic_optimizer=self.opt_d,
            row_semantics="conditional",
            seed=seed,
            penalty=self.penalty,
            streams=policy_streams,
        )
        if recipe.effective_critic_formulation in _NO_EMA_FORMULATIONS and hasattr(self.policy, "ema_critic"):
            self.policy.ema_critic = None
        self.prior_noise_rng = _stream("noise", "prior", "gaussian")
        self.input_noise_rng = _stream("noise", "critic", "input")
        self.noisy_critic = InputNoise(D, generator=self.input_noise_rng)

    def draw_prior(self, batch_size: int) -> tuple[torch.Tensor, torch.LongTensor]:
        return self.prior.sample(batch_size, generator=self.policy.latent_generator, noise_generator=self.prior_noise_rng)

    def state_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "G": self.G.state_dict(),
            "D": self.D.state_dict(),
            "prior": self.prior.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "policy": self.policy.state_dict(),
            "prior_noise_rng": self.prior_noise_rng.get_state().clone(),
            "input_noise_rng": self.input_noise_rng.get_state().clone(),
        }
        if self.E is not None:
            payload["E"] = self.E.state_dict()
        if hasattr(self.regularizer, "state_dict"):
            payload["regularizer"] = self.regularizer.state_dict()
        if self.transport is not None and hasattr(self.transport, "state_dict"):
            payload["transport"] = self.transport.state_dict()
        return payload

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.G.load_state_dict(state["G"])
        self.D.load_state_dict(state["D"])
        self.prior.load_state_dict(state["prior"])
        if self.E is not None and "E" in state:
            self.E.load_state_dict(state["E"])
        self.opt_g.load_state_dict(state["opt_g"])
        self.opt_d.load_state_dict(state["opt_d"])
        self.policy.load_state_dict(state["policy"])
        self.prior_noise_rng.set_state(state["prior_noise_rng"].clone())
        self.input_noise_rng.set_state(state["input_noise_rng"].clone())
        if "regularizer" in state and hasattr(self.regularizer, "load_state_dict"):
            self.regularizer.load_state_dict(state["regularizer"])
        if "transport" in state and self.transport is not None and hasattr(self.transport, "load_state_dict"):
            self.transport.load_state_dict(state["transport"])


class FiberCondAndBiGANFixture:
    """Public-components fixture for Law 3.3 conditional tail fiber and continuous BiGAN tasks."""

    def __init__(
        self,
        task_id: str = "fl_law3_fiber_cond_and_bigan",
        *,
        device: str | torch.device = "cpu",
        seed: int = DEFAULT_SEED,
        recipe_name: str = "axiom",
        max_steps: int | None = None,
        recipe_overrides: dict[str, Any] | None = None,
        components: Any = None,
    ) -> None:
        if task_id not in _PUBLIC_COMPONENT_TASKS:
            raise ValueError(f"unsupported public_components aligned_laws_123 task: {task_id!r}")
        self.task_id = task_id
        self._has_cond = task_id in ("fl_law3_fiber_cond_and_bigan", "fl_law3_cond_fiber_tail")
        self._has_bigan = task_id in ("fl_law3_fiber_cond_and_bigan", "fl_law3_bigan_continuous_inv")
        self.spec = deepcopy(SPECS[self.task_id])
        self.device = torch.device(device)
        self.seed = int(seed)
        self.limit = int(self.spec["steps"] if max_steps is None else max_steps)
        self.recipe = (
            components.recipe
            if components is not None
            else _resolve_recipe(self.spec, recipe_name, recipe_overrides, self.limit)
        )
        self.api_components = [
            "particlegan.Recipe",
            "particlegan.init.deterministic_orthogonal_",
            "particlegan.Recipe.make_optimizers",
            "particlegan.Recipe.make_loss",
            "particlegan.Recipe.make_critic_penalty",
            "particlegan.UpdatePolicy",
        ]
        self.cond_arm: _PublicComponentsArm | None = None
        self.bigan_arm: _PublicComponentsArm | None = None

        with construction_rng(self.seed, self.device):
            if self._has_cond:
                g_cond = ConditionalFiberGenerator(z_dim=2, cond_dim=2, strata=_FIBER_STRATA, hidden=64, out_dim=2).to(self.device)
                d_cond = ConditionalFiberCritic(x_dim=2, cond_dim=2 + _FIBER_STRATA, hidden=64).to(self.device)
                if components is not None:
                    components.initialize(g_cond, component="generator")
                    components.initialize(d_cond, component="discriminator")
                else:
                    init.deterministic_orthogonal_(g_cond, seed=_seed_int("fiber_cond:G", self.seed))
                    init.deterministic_orthogonal_(d_cond, seed=_seed_int("fiber_cond:D", self.seed))
                p_cond = _make_prior_from_spec(
                    self.recipe, self.spec["prior"], device=self.device, seed=self.seed, tag="fiber_cond", components=components,
                )
                self.cond_arm = _PublicComponentsArm(
                    recipe=self.recipe, G=g_cond, D=d_cond, prior=p_cond, encoder=None,
                    device=self.device, seed=self.seed, limit=self.limit, tag="fiber_cond", components=components,
                )

            if self._has_bigan:
                is_primary_bigan = not self._has_cond
                g_bg = BiGANGenerator(z_dim=2, hidden=64, layers=2).to(self.device)
                e_bg = BiGANEncoder(z_dim=2, hidden=64, layers=2, fourier=2).to(self.device)
                d_bg = BiGANJointCritic(z_dim=2, hidden=64, layers=2, fourier=2).to(self.device)
                if components is not None:
                    components.initialize(g_bg, component="generator" if is_primary_bigan else "bigan_generator")
                    components.initialize(e_bg, component="encoder" if is_primary_bigan else "bigan_encoder")
                    components.initialize(d_bg, component="discriminator" if is_primary_bigan else "bigan_discriminator")
                else:
                    init.deterministic_orthogonal_(g_bg, seed=_seed_int("fiber_bigan:G", self.seed))
                    init.deterministic_orthogonal_(e_bg, seed=_seed_int("fiber_bigan:E", self.seed))
                    init.deterministic_orthogonal_(d_bg, seed=_seed_int("fiber_bigan:D", self.seed))
                p_bg = _make_prior_from_spec(
                    self.recipe, self.spec["prior"], device=self.device, seed=self.seed,
                    tag="fiber_bigan", components=components, aux_name=None if is_primary_bigan else "bigan",
                )
                self.bigan_arm = _PublicComponentsArm(
                    recipe=self.recipe, G=g_bg, D=d_bg, prior=p_bg, encoder=e_bg,
                    device=self.device, seed=self.seed, limit=self.limit,
                    tag="fiber_bigan", components=components, arm_prefix="" if is_primary_bigan else "bigan",
                )

        primary = self.cond_arm if self.cond_arm is not None else self.bigan_arm
        assert primary is not None
        self.G = primary.G
        self.D = primary.D
        self.prior = primary.prior
        self.opt_g = primary.opt_g
        self.opt_d = primary.opt_d
        self.penalty = primary.penalty
        self.aux_components = (
            {"bigan": self.bigan_arm}
            if (self.cond_arm is not None and self.bigan_arm is not None)
            else {}
        )

        self.data_rng = (
            components.streams.generator("data", component="cond_target", purpose="training", device="cpu")
            if components is not None
            else torch.Generator(device="cpu").manual_seed(_seed_int("fiber_cond:data", self.seed))
        )
        self.bigan_data_rng = (
            components.streams.generator("data", component="bigan_target", purpose="training", device="cpu")
            if components is not None
            else torch.Generator(device="cpu").manual_seed(_seed_int("fiber_bigan:data", self.seed))
        )
        self._batch_sequence_sha256 = hashlib.sha256(f"{VERSION}:{self.task_id}".encode("utf-8")).hexdigest()

    @property
    def completed_steps(self) -> int:
        primary = self.cond_arm if self.cond_arm is not None else self.bigan_arm
        assert primary is not None
        return int(primary.policy.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def _step_cond_arm(self, real_y: torch.Tensor, c: torch.Tensor, strata: torch.Tensor) -> dict[str, Any]:
        arm = self.cond_arm
        assert arm is not None
        cond = _encode_fiber_cond(c, strata)
        base_prior = unwrap_prior(arm.prior)
        postproc = bool(getattr(arm.prior, "postprocesses_generated", False))
        with torch.autograd.set_multithreading_enabled(False):
            arm.D.train()
            arm.G.eval()
            noise = arm.policy.begin_step(real_y, execution_limit=self.limit)
            arm.noisy_critic.std = noise.input_sigma
            with torch.no_grad():
                z_d, _ = arm.draw_prior(len(real_y))
                fake_d = arm.G(z_d, cond)
                if postproc:
                    fake_d = arm.prior.postprocess_generated(fake_d)
            arm.policy.observe_support(z_d)
            arm.policy.observe_critic_pair(real_y, fake_d)
            loss_adv_d = arm.loss.d_loss(arm.noisy_critic(real_y, cond), arm.noisy_critic(fake_d, cond))
            reg_d = arm.penalty(arm.noisy_critic, real_y, fake_d, cond)
            total_d = loss_adv_d + reg_d
            arm.opt_d.zero_grad(set_to_none=True)
            arm.policy.before_critic_backward()
            total_d.backward()
            arm.opt_d.step()
            arm.policy.after_critic_step()

            with critic_g_step_mode(arm.D):
                arm.G.train()
                z_g, idx_g = arm.draw_prior(len(real_y))
                fake_g = arm.G(z_g, cond)
                if postproc:
                    fake_g = arm.prior.postprocess_generated(fake_g)
                arm.policy.observe_sampled_rows(idx_g)
                if hasattr(arm.opt_g, "bind_origin_sample"):
                    arm.opt_g.bind_origin_sample(fake_g)
                loss_adv_g = arm.loss.g_loss(arm.noisy_critic(fake_g, cond), arm.noisy_critic(real_y, cond))
                prior_reg = arm.recipe.prior_regularization(base_prior.z, regularizer=arm.regularizer, prior=arm.prior)
                loss_g = loss_adv_g + prior_reg
                if isinstance(arm.prior, ManipulatedPrior) and arm.prior.has_regularizer:
                    loss_g = loss_g + arm.prior.regularize(base_prior.z, sampled_codes=z_g, indices=idx_g, generated=fake_g)
                if arm.transport is not None:
                    loss_g = arm.transport.add(loss_g, fake_g, real_y)
                arm.opt_g.zero_grad(set_to_none=True)
                arm.policy.before_generator_backward()
                if arm.recipe.constraint_geometry_mode != "none":
                    constraint_geometry_backward(loss_g, arm.opt_g, (loss_adv_g,))
                else:
                    loss_g.backward()
                arm.policy.after_generator_backward(
                    loss_gan=loss_adv_g.detach(),
                    loss_critic=loss_adv_d.detach(),
                )
                arm.opt_g.step()
                arm.policy.after_generator_step()
            arm.policy.finish_step()
        return {
            "loss_d": float(loss_adv_d.detach().item()),
            "loss_g": float(loss_g.detach().item()),
            "penalty_stats": getattr(arm.penalty, "last_stats", None),
        }

    def _step_bigan_arm(self, real_x: torch.Tensor) -> dict[str, Any]:
        arm = self.bigan_arm
        assert arm is not None and arm.E is not None
        base_prior = unwrap_prior(arm.prior)
        postproc = bool(getattr(arm.prior, "postprocesses_generated", False))
        with torch.autograd.set_multithreading_enabled(False):
            arm.D.train()
            arm.G.eval()
            arm.E.eval()
            with torch.no_grad():
                enc_d = arm.E(real_x)
            joint_r = torch.cat((real_x, enc_d), dim=-1)
            noise = arm.policy.begin_step(joint_r, execution_limit=self.limit)
            arm.noisy_critic.std = noise.input_sigma
            with torch.no_grad():
                z_d, _ = arm.draw_prior(len(real_x))
                fx_d = arm.G(z_d)
                if postproc:
                    fx_d = arm.prior.postprocess_generated(fx_d)
            joint_f = torch.cat((fx_d, z_d), dim=-1)
            arm.policy.observe_support(z_d)
            arm.policy.observe_critic_pair(joint_r, joint_f)
            loss_adv_d = arm.loss.d_loss(arm.noisy_critic(joint_r), arm.noisy_critic(joint_f))
            reg_d = arm.penalty(arm.noisy_critic, joint_r, joint_f)
            total_d = loss_adv_d + reg_d
            arm.opt_d.zero_grad(set_to_none=True)
            arm.policy.before_critic_backward()
            total_d.backward()
            arm.opt_d.step()
            arm.policy.after_critic_step()

            with critic_g_step_mode(arm.D):
                arm.G.train()
                arm.E.train()
                z_g, idx_g = arm.draw_prior(len(real_x))
                fx_g = arm.G(z_g)
                if postproc:
                    fx_g = arm.prior.postprocess_generated(fx_g)
                enc_g = arm.E(real_x)
                jr_g = torch.cat((real_x, enc_g), dim=-1)
                jf_g = torch.cat((fx_g, z_g), dim=-1)
                arm.policy.observe_sampled_rows(idx_g)
                if hasattr(arm.opt_g, "bind_origin_sample"):
                    arm.opt_g.bind_origin_sample(jf_g)
                loss_adv_g = arm.loss.joint_g_loss(arm.noisy_critic(jf_g), arm.noisy_critic(jr_g))
                prior_reg = arm.recipe.prior_regularization(base_prior.z, regularizer=arm.regularizer, prior=arm.prior)
                loss_g = loss_adv_g + prior_reg
                if isinstance(arm.prior, ManipulatedPrior) and arm.prior.has_regularizer:
                    loss_g = loss_g + arm.prior.regularize(base_prior.z, sampled_codes=z_g, indices=idx_g, generated=fx_g)
                if arm.transport is not None:
                    loss_g = arm.transport.add(loss_g, fx_g, real_x)
                arm.opt_g.zero_grad(set_to_none=True)
                arm.policy.before_generator_backward()
                if arm.recipe.constraint_geometry_mode != "none":
                    constraint_geometry_backward(loss_g, arm.opt_g, (loss_adv_g,))
                else:
                    loss_g.backward()
                arm.policy.after_generator_backward(
                    loss_gan=loss_adv_g.detach(),
                    loss_critic=loss_adv_d.detach(),
                )
                arm.opt_g.step()
                arm.policy.after_generator_step()
            arm.policy.finish_step()
        out = {
            "bigan_loss_d": float(loss_adv_d.detach().item()),
            "bigan_loss_g": float(loss_g.detach().item()),
            "bigan_penalty_stats": getattr(arm.penalty, "last_stats", None),
        }
        if not self._has_cond:
            out["loss_d"] = out["bigan_loss_d"]
            out["loss_g"] = out["bigan_loss_g"]
            out["penalty_stats"] = out["bigan_penalty_stats"]
        return out

    def step(self) -> dict[str, Any]:
        bs = int(self.recipe.batch_size)
        h = hashlib.sha256(bytes.fromhex(self._batch_sequence_sha256))
        out: dict[str, Any] = {}
        if self._has_cond:
            y_cpu, c_cpu, s_cpu = sample_fiber_batch(bs, self.data_rng)
            h.update(y_cpu.numpy().tobytes())
            h.update(c_cpu.numpy().tobytes())
        if self._has_bigan:
            bg_cpu = sample_bigan4_target(bs, self.bigan_data_rng)
            h.update(bg_cpu.numpy().tobytes())
        self._batch_sequence_sha256 = h.hexdigest()

        if self._has_cond:
            out.update(self._step_cond_arm(y_cpu.to(self.device), c_cpu.to(self.device), s_cpu.to(self.device)))
        if self._has_bigan:
            out.update(self._step_bigan_arm(bg_cpu.to(self.device)))
        return out

    def observe(self, *, n: int | None = None, seed: int | None = None) -> dict[str, Any]:
        eval_n = int(self.spec["eval_samples"] if n is None else n)
        eval_seed = self.seed + 10000 if seed is None else int(seed)
        ev_cpu = torch.Generator(device="cpu").manual_seed(_seed_int(f"{self.task_id}:eval:cpu", eval_seed))
        ev_dev_a = torch.Generator(device=self.device).manual_seed(_seed_int(f"{self.task_id}:eval:za", eval_seed))
        ev_dev_b = torch.Generator(device=self.device).manual_seed(_seed_int(f"{self.task_id}:eval:zb", eval_seed))

        y_gen = c_cpu = s_cpu = None
        bg_gen = bg_rec = bg_real_cpu = None

        if self._has_cond:
            assert self.cond_arm is not None
            per_stratum = max(256, eval_n // _FIBER_STRATA)
            _, c_cpu, s_cpu = sample_fiber_tail_batch(per_stratum, ev_cpu)
            n_cond = len(c_cpu)
            wa = self.cond_arm.G.training
            self.cond_arm.G.eval()
            try:
                with torch.no_grad():
                    za, _ = self.cond_arm.prior.sample(n_cond, generator=ev_dev_a, noise_generator=ev_dev_a)
                    cond = _encode_fiber_cond(c_cpu.to(self.device), s_cpu.to(self.device))
                    y_gen = self.cond_arm.G(za, cond)
            finally:
                self.cond_arm.G.train(wa)

        if self._has_bigan:
            assert self.bigan_arm is not None and self.bigan_arm.E is not None
            bg_real_cpu = sample_bigan4_target(eval_n, ev_cpu)
            wb, we = self.bigan_arm.G.training, self.bigan_arm.E.training
            self.bigan_arm.G.eval()
            self.bigan_arm.E.eval()
            try:
                with torch.no_grad():
                    zb, _ = self.bigan_arm.prior.sample(eval_n, generator=ev_dev_b, noise_generator=ev_dev_b)
                    bg_gen = self.bigan_arm.G(zb)
                    bg_rec = self.bigan_arm.G(self.bigan_arm.E(bg_real_cpu.to(self.device)))
            finally:
                self.bigan_arm.G.train(wb)
                self.bigan_arm.E.train(we)

        if self.task_id == "fl_law3_cond_fiber_tail":
            assert y_gen is not None
            return score_fl_law3_cond_fiber_tail(y_gen, cond_contexts=c_cpu, cond_strata=s_cpu)
        if self.task_id == "fl_law3_bigan_continuous_inv":
            assert bg_gen is not None
            return score_fl_law3_bigan_continuous_inv(bg_gen, bigan_recons=bg_rec, bigan_real=bg_real_cpu)
        assert y_gen is not None
        return score_fl_law3_fiber_cond_and_bigan(
            y_gen,
            cond_contexts=c_cpu,
            cond_strata=s_cpu,
            bigan_samples=bg_gen,
            bigan_recons=bg_rec,
            bigan_real=bg_real_cpu,
        )

    def state_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": 2,
            "version": VERSION,
            "task_id": self.task_id,
            "seed": self.seed,
            "recipe_signature": self.recipe.to_dict(),
            "data_rng": self.data_rng.get_state().clone(),
            "bigan_data_rng": self.bigan_data_rng.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }
        if self.cond_arm is not None:
            payload["cond_arm"] = self.cond_arm.state_dict()
        if self.bigan_arm is not None:
            payload["bigan_arm"] = self.bigan_arm.state_dict()
        return payload

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("schema_version") != 2 or state.get("task_id") != self.task_id:
            raise ValueError(f"incompatible aligned_laws_123 checkpoint for {self.task_id!r}")
        if state.get("recipe_signature") != self.recipe.to_dict():
            raise ValueError("aligned_laws_123 checkpoint recipe mismatch")
        self.seed = int(state["seed"])
        if self.cond_arm is not None:
            self.cond_arm.load_state_dict(state["cond_arm"])
        if self.bigan_arm is not None:
            self.bigan_arm.load_state_dict(state["bigan_arm"])
        self.data_rng.set_state(state["data_rng"].clone())
        self.bigan_data_rng.set_state(state["bigan_data_rng"].clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


def build_case(
    case_id: str,
    *,
    device: str | torch.device = "cpu",
    seed: int = DEFAULT_SEED,
    recipe_name: str = "axiom",
    max_steps: int | None = None,
    recipe_overrides: dict[str, Any] | None = None,
    components: Any = None,
):
    if case_id in _PUBLIC_COMPONENT_TASKS:
        return FiberCondAndBiGANFixture(
            task_id=case_id,
            device=device,
            seed=seed,
            recipe_name=recipe_name,
            max_steps=max_steps,
            recipe_overrides=recipe_overrides,
            components=components,
        )
    return AlignedLaws123Fixture(
        case_id,
        device=device,
        seed=seed,
        recipe_name=recipe_name,
        max_steps=max_steps,
        recipe_overrides=recipe_overrides,
        components=components,
    )
