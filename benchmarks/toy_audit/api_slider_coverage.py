"""Public-API Cross-Family Forge tasks for PR #748 Continuous-Conditioned & Slider Coverage Laws.

Implements seven self-contained, strictly public-API benchmarks (protocol seed 0,
``particlegan.init.deterministic_orthogonal_``, isolated checkpointed RNGs, oracle &
destructive scorer controls, and actual-training GIF views) covering confirmed Laws 2–4
continuous-conditioned, high-D fiber, small-batch, and hook-injected adapter regimes:

Tier 1 Required:
  1. ``cap_cond_carrier_lockdown`` — Gap 1: High-SNR direct vs residual carrier lockdown (Law 3/4).
  2. ``cap_cond_fiber_bipolar_det`` — Gap 4B: Deterministic B=2 high-D bipolar z-splitting (Law 3).
  3. ``cap_cond_secant_and_thermal`` — Gap 5: Conditional 2-arg, hook-injected & thermal settling (Law 4).

Tier 2 Stretch:
  4. ``cap_highd_cond_fiber_bank`` — Gap 4A: High-D (64->512, 8->512) stochastic conditional fiber bank (Law 3).
  5. ``cap_cond_finite_sample_memorization`` — Gap 2: Cont-cond 3-curve finite-N=256 RGB32 memorization (Law 2.4).
  6. ``cap_small_batch_critic_generalization`` — Gap 3: Small-batch (B=4, B=2) finite-N=256 RGB32 generalization (Law 2.4).

Tier 4 Stretch:
  7. ``slider_adapter_combined_stretch`` — Exp 7: Combined spatial [32,8,8] high-SNR, finite-N, B=2,
     hook-injected LoRA bottleneck slider stretch (Laws 2–4).
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.cifar_toy.metrics import (
    compute_class_coverage,
    compute_fid,
    compute_pixel_diversity_ratio,
    feature_moments,
)
from benchmarks.toy_audit.api_bn_dcgan_rgb32 import (
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    NUM_CLASSES,
    OfflineMultiScaleImageEvaluator,
    RadfordBNGenerator,
    sample_continuous_rgb32,
)
from benchmarks.toy_audit.api_finite_sample_memorization import (
    LeanGNResBlock,
    LeanGNResCritic32,
)
from particlegan import (
    GANTrainer,
    InputNoise,
    MoGParticlePrior,
    Recipe,
    UpdatePolicy,
    bind_formulation_records,
    configure_bf16_autocast,
    critic_g_step_mode,
    float_output,
    get_recipe,
    init,
    unwrap_prior,
    uses_bf16_autocast,
    uses_channels_last,
)
from particlegan.optim.constraint_geometry import constraint_geometry_backward
from particlegan.priors import ManipulatedPrior

from .reproducibility import DEFAULT_SEED, construction_rng

VERSION = "slider-coverage-v1"
_CHECKPOINT_SCHEMA_VERSION = 1

TASKS: tuple[str, ...] = (
    "cap_cond_carrier_lockdown",
    "cap_cond_fiber_bipolar_det",
    "cap_cond_secant_and_thermal",
    "cap_highd_cond_fiber_bank",
    "cap_cond_finite_sample_memorization",
    "cap_small_batch_critic_generalization",
    "slider_adapter_combined_stretch",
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
    "unified_v16",
    "unified_v17",
    "unified_v18",
    "unified_v19",
    "unified_v20",
    "unified_v21",
    "r4_autograd_critic",
    "cond_fiber",
    "minimal",
    "axiom",
    "axiom_v7",
    "wfr_core",
})

# Shared physical constants matching experiments/slider_laws/
SNR_RATIO = 13.7
C_DIM_RGB = 16
DRIFT_RMS_4A = 2.0
FIBER_STD_4A = 0.20
ORTH_NOISE_L2_4A = 0.15
STIFF_GAMMA = 22.0
RING_RADIUS = 3.0
RING_SIGMA = 0.10
RING_HQ_RADIUS = 0.40
RING_COORD_RMS = math.sqrt((RING_RADIUS ** 2 + 2.0 * (RING_SIGMA ** 2)) / 2.0)
COND_RING_SHIFT = 1.5
SHIFTED_RING_COORD_RMS = math.sqrt(RING_COORD_RMS ** 2 + 0.5 * (COND_RING_SHIFT ** 2))
THERMAL_COND_RHO = 0.75
THERMAL_COND_FIBER_STD = math.sqrt(1.0 - THERMAL_COND_RHO ** 2)
SLIDER_CHANNELS = 32
SLIDER_SPATIAL = 8
SLIDER_DIM = SLIDER_CHANNELS * SLIDER_SPATIAL * SLIDER_SPATIAL
SLIDER_RANK = 16

_PALETTES = torch.tensor(
    [
        [0.92, 0.22, 0.20],
        [0.20, 0.78, 0.28],
        [0.18, 0.42, 0.94],
        [0.95, 0.78, 0.16],
        [0.86, 0.24, 0.84],
        [0.16, 0.82, 0.86],
        [0.96, 0.50, 0.14],
        [0.54, 0.30, 0.90],
        [0.64, 0.88, 0.22],
        [0.94, 0.44, 0.66],
    ],
    dtype=torch.float32,
)

# ---------------------------------------------------------------------------
# Frozen Task Specifications & Problem-Only Numerical Thresholds
# ---------------------------------------------------------------------------

THRESHOLDS: dict[str, list[list[Any]]] = {
    "cap_cond_carrier_lockdown": [
        ["finite_fraction", "==", 1.0],
        ["direct_rel_delta_l2_err", "<=", 0.20],
        ["direct_delta_cos", ">=", 0.96],
        ["direct_min_step_scale_while_err_ge_0_50", ">=", 0.50],
        ["direct_critic_slope_med", ">=", 0.01],
        ["residual_rel_delta_l2_err", "<=", 0.20],
        ["residual_delta_cos", ">=", 0.96],
        ["residual_critic_slope_med", ">=", 0.01],
    ],
    "cap_cond_fiber_bipolar_det": [
        ["finite_fraction", "==", 1.0],
        ["const_spurious_z_spread_ratio", "<=", 0.10],
        ["const_orth_z_spread_ratio", "<=", 0.08],
        ["const_rel_delta_l2_err", "<=", 0.25],
        ["const_critic_slope_med", ">=", 0.01],
        ["nl_spurious_z_spread_ratio", "<=", 0.10],
        ["nl_orth_z_spread_ratio", "<=", 0.08],
        ["nl_rel_delta_l2_err", "<=", 0.25],
        ["nl_critic_slope_med", ">=", 0.01],
    ],
    "cap_cond_secant_and_thermal": [
        ["finite_fraction", "==", 1.0],
        ["cond_mode_coverage_frac", "==", 1.0],
        ["cond_hq_fraction", ">=", 0.85],
        ["cond_mass_tv", "<=", 0.15],
        ["cond_sw1", "<=", 0.15],
        ["cond_overshoot_frac", "<=", 0.05],
        ["cond_max_delta_rel", "<=", 2.0],
        ["cond_critic_slope_med", ">=", 0.01],
        ["hook_mode_coverage_frac", "==", 1.0],
        ["hook_hq_fraction", ">=", 0.80],
        ["hook_mass_tv", "<=", 0.15],
        ["hook_sw1", "<=", 0.22],
        ["hook_overshoot_frac", "<=", 0.05],
        ["hook_max_delta_rel", "<=", 2.0],
        ["hook_critic_slope_med", ">=", 0.01],
        ["thermal_mean_err", "<=", 0.08],
        ["thermal_cov_err", "<=", 0.20],
        ["thermal_late_mean_ptp", "<=", 0.05],
        ["thermal_late_step_jitter_rms", "<=", 0.01],
    ],
    "cap_highd_cond_fiber_bank": [
        ["finite_fraction", "==", 1.0],
        ["hiboth_cond_mean_nmse", "<=", 0.15],
        ["hiboth_fiber_std_ratio_err", "<=", 0.25],
        ["hiboth_tail_cov_eig_max", "<=", 1.45],
        ["hiboth_tail_cov_eig_min", ">=", 0.55],
        ["hiboth_critic_slope_med", ">=", 0.01],
        ["hidx_cond_mean_nmse", "<=", 0.15],
        ["hidx_fiber_std_ratio_err", "<=", 0.25],
        ["hidx_tail_cov_eig_max", "<=", 1.45],
        ["hidx_tail_cov_eig_min", ">=", 0.55],
        ["hidx_critic_slope_med", ">=", 0.01],
    ],
    "cap_cond_finite_sample_memorization": [
        ["finite_fraction", "==", 1.0],
        ["arm_a_feature_fid", "<=", 45.0],
        ["arm_a_class_coverage", ">=", 0.90],
        ["arm_a_nn_gen_ratio", ">=", 0.85],
        ["arm_a_cond_color_corr", ">=", 0.70],
        ["arm_a_critic_slope_med", ">=", 0.01],
        ["arm_b_feature_fid", "<=", 55.0],
        ["arm_b_class_coverage", ">=", 0.90],
        ["arm_b_nn_gen_ratio", ">=", 0.85],
        ["arm_b_r_v", "<=", 0.55],
        ["arm_b_cond_color_corr", ">=", 0.65],
        ["arm_b_critic_slope_med", ">=", 0.01],
        ["arm_c_feature_fid", "<=", 45.0],
        ["arm_c_pixel_diversity_ratio", ">=", 0.75],
        ["arm_c_pixel_diversity_ratio", "<=", 1.25],
        ["arm_c_class_coverage", ">=", 0.90],
        ["arm_c_nn_gen_ratio", ">=", 0.85],
        ["arm_c_r_v", "<=", 0.45],
        ["arm_c_acc_gap", "<=", 0.25],
        ["arm_c_cond_color_corr", ">=", 0.70],
        ["arm_c_critic_slope_med", ">=", 0.01],
    ],
    "cap_small_batch_critic_generalization": [
        ["finite_fraction", "==", 1.0],
        ["stream_b4_feature_fid", "<=", 45.0],
        ["stream_b4_class_coverage", ">=", 0.90],
        ["stream_b4_nn_gen_ratio", ">=", 0.85],
        ["stream_b4_critic_slope_med", ">=", 0.01],
        ["finite_b4_feature_fid", "<=", 45.0],
        ["finite_b4_pixel_diversity_ratio", ">=", 0.75],
        ["finite_b4_pixel_diversity_ratio", "<=", 1.25],
        ["finite_b4_class_coverage", ">=", 0.90],
        ["finite_b4_nn_gen_ratio", ">=", 0.85],
        ["finite_b4_r_v", "<=", 0.45],
        ["finite_b4_acc_gap", "<=", 0.25],
        ["finite_b4_critic_slope_med", ">=", 0.01],
        ["finite_b2_feature_fid", "<=", 45.0],
        ["finite_b2_pixel_diversity_ratio", ">=", 0.75],
        ["finite_b2_pixel_diversity_ratio", "<=", 1.25],
        ["finite_b2_class_coverage", ">=", 0.90],
        ["finite_b2_nn_gen_ratio", ">=", 0.85],
        ["finite_b2_r_v", "<=", 0.45],
        ["finite_b2_acc_gap", "<=", 0.25],
        ["finite_b2_critic_slope_med", ">=", 0.01],
    ],
    "slider_adapter_combined_stretch": [
        ["finite_fraction", "==", 1.0],
        ["combined_rel_delta_l2_err", "<=", 0.25],
        ["combined_delta_cos", ">=", 0.94],
        ["combined_r_v", "<=", 0.45],
        ["combined_acc_gap", "<=", 0.25],
        ["combined_spurious_z_spread_ratio", "<=", 0.10],
        ["combined_orth_z_spread_ratio", "<=", 0.08],
        ["combined_overshoot_frac", "<=", 0.05],
        ["combined_critic_slope_med", ">=", 0.01],
        ["combined_min_step_scale_while_err_ge_0_40", ">=", 0.50],
        ["ctrl_rel_delta_l2_err", "<=", 0.25],
        ["ctrl_delta_cos", ">=", 0.94],
        ["ctrl_critic_slope_med", ">=", 0.01],
    ],
}

SPECS: dict[str, dict[str, Any]] = {
    "cap_cond_carrier_lockdown": {
        "task_id": "cap_cond_carrier_lockdown",
        "case_id": "cap_cond_carrier_lockdown",
        "kind": "cap_cond_carrier_lockdown",
        "law": "law3_cond_fiber",
        "capability": "deconfound_conditional_fiber_and_tails",
        "title": "Capability Probe: High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D)",
        "goal": (
            "Recover a smooth nonlinear 64D conditional edit delta(c) under high carrier-to-edit "
            "SNR=13.7x in direct mode (x = c + delta(c)) matching the matched residual control "
            "(x = delta(c)) without premature false-convergence critic lockdown "
            "(rel_delta_l2_err <= 0.20, delta_cos >= 0.96, min_step_scale_while_err_ge_0_50 >= 0.50, "
            "critic_slope_med >= 0.01)."
        ),
        "target": (
            "64D paired direct (x = c + delta(c)) and residual (x = delta(c)) conditional fibers "
            "at SNR=13.7x with 5% intra-fiber noise (B=16, P=64, MoG sigma=0.25)."
        ),
        "execution_path": "public_components",
        "paired_arm_scope": "direct_vs_residual_high_snr_carrier",
        "resources": {"num_particles": 64, "z_dim": 4, "batch_size": 16},
        "prior": {"kind": "mog", "sigma": 0.25, "standardize": False},
        "model": {
            "family": "high_snr_residual_mlp64_and_cond_mlp_critic",
            "dim": 64,
            "hidden_dim": 128,
            "out_scale": 0.1,
            "snr_ratio": SNR_RATIO,
        },
        "steps": 1200,
        "eval_samples": 256,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "cap_cond_fiber_bipolar_det": {
        "task_id": "cap_cond_fiber_bipolar_det",
        "case_id": "cap_cond_fiber_bipolar_det",
        "kind": "cap_cond_fiber_bipolar_det",
        "law": "law3_cond_fiber",
        "capability": "deconfound_conditional_fiber_and_tails",
        "title": "Capability Probe: B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting",
        "goal": (
            "Suppress spurious bipolar latent z-splitting and recover deterministic 512D high-SNR "
            "(13.7x) conditional edits (Var(y|c)=0) at minibatch B=2 on both shared-edit and "
            "nonlinear zero-mean targets with live D(x,c) and zero-init adapter up-projection "
            "(spurious_z_spread_ratio <= 0.10, orth_z_spread_ratio <= 0.08, rel_delta_l2_err <= 0.25, "
            "critic_slope_med >= 0.01)."
        ),
        "target": (
            "512D deterministic high-SNR (13.7x) direct-carrier targets (shared_edit and "
            "nonlinear_zero_mean, Var(y|c)=0) trained at B=2 with live conditional critic."
        ),
        "execution_path": "public_components",
        "paired_arm_scope": "const_and_nonlinear_b2_deterministic_fiber",
        "resources": {"num_particles": 64, "z_dim": 4, "batch_size": 2},
        "prior": {"kind": "mog", "sigma": 0.25, "standardize": False},
        "model": {
            "family": "direct_prior_toy_adapter_512_zero_init_up_and_cond_mlp_critic",
            "dim": 512,
            "proj_dim": 16,
            "hidden_dim": 64,
            "rank": 16,
            "zero_init_up": True,
            "snr_ratio": SNR_RATIO,
        },
        "steps": 1200,
        "eval_samples": 32,
        "observations": 16,
        "minimum_stable_checks": 3,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "cap_cond_secant_and_thermal": {
        "task_id": "cap_cond_secant_and_thermal",
        "case_id": "cap_cond_secant_and_thermal",
        "kind": "cap_cond_secant_and_thermal",
        "law": "law4_narrow_trust",
        "capability": "control_functional_trust_and_kreiss_transients",
        "title": "Capability Probe: Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling",
        "goal": (
            "Keep realized functional-step secant trust active on stiff cubic 2-arg conditional "
            "G(z,c) shifted-ring (hq >= 0.85, sw1 <= 0.15) and hook-injected frozen-backbone "
            "adapters (hq >= 0.80, sw1 <= 0.22; both overshoot_frac <= 0.05, max_delta_rel <= 2.0, "
            "full mode coverage) while sustaining smooth conditional 2D Gaussian thermal equilibrium "
            "settling (mean_err <= 0.08, cov_err <= 0.20, late_mean_ptp <= 0.05, "
            "late_step_jitter_rms <= 0.01)."
        ),
        "target": (
            "Three synchronous Law 4 arms: 2-arg conditional translated 4-mode ring (y=ring4+1.5*c, gamma=22), "
            "hook-injected 8-mode ring (gamma=22), and conditional 2D Gaussian thermal equilibrium."
        ),
        "execution_path": "public_components",
        "paired_arm_scope": "cond2arg_hook_and_thermal_trust_suite",
        "resources": {"num_particles": 128, "z_dim": 4, "batch_size": 64},
        "prior": {"kind": "mog", "sigma": 0.10, "standardize": False},
        "model": {
            "family": "stiff_cubic_mlp_2arg_hook_adapter_and_thermal_mlp",
            "stiff_gamma": STIFF_GAMMA,
            "ring_radius": RING_RADIUS,
            "ring_sigma": RING_SIGMA,
            "thermal_rho": THERMAL_COND_RHO,
        },
        "steps": 1600,
        "eval_samples": 2048,
        "observations": 16,
        "minimum_stable_checks": 3,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "cap_highd_cond_fiber_bank": {
        "task_id": "cap_highd_cond_fiber_bank",
        "case_id": "cap_highd_cond_fiber_bank",
        "kind": "cap_highd_cond_fiber_bank",
        "law": "law3_cond_fiber",
        "capability": "deconfound_conditional_fiber_and_tails",
        "title": "Capability Probe: High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512)",
        "goal": (
            "Recover conditional fiber mean and outer-tail covariance beyond low-D bank caps "
            "(d_c=64, d_x=512 and d_c=8, d_x=512) on an isometrically embedded 4D stochastic "
            "conditional fiber with 10x drift-to-fiber ratio (cond_mean_nmse <= 0.15, "
            "fiber_std_ratio_err <= 0.25, tail_cov_eig in [0.55, 1.45], critic_slope_med >= 0.01)."
        ),
        "target": (
            "Isometric 4D affine+nonlinear stochastic conditional fiber (drift RMS=2.0, fiber std=0.20) "
            "embedded in (d_c=64, d_x=512) and (d_c=8, d_x=512) with constant orthogonal L2 noise 0.15."
        ),
        "execution_path": "public_components",
        "paired_arm_scope": "highd_dc64_dx512_and_dc8_dx512_fiber_bank",
        "resources": {"num_particles": 64, "z_dim": 4, "batch_size": 16},
        "prior": {"kind": "mog", "sigma": 0.25, "standardize": False},
        "model": {
            "family": "cond_fiber_mlp256_highd_512",
            "hidden_dim": 256,
            "k_intrinsic": 4,
            "arms": {"hiboth": [64, 512], "hidx": [8, 512]},
        },
        "steps": 1600,
        "eval_samples": 64,
        "observations": 16,
        "minimum_stable_checks": 3,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "cap_cond_finite_sample_memorization": {
        "task_id": "cap_cond_finite_sample_memorization",
        "case_id": "cap_cond_finite_sample_memorization",
        "kind": "cap_cond_finite_sample_memorization",
        "law": "law2_gen",
        "capability": "resist_finite_sample_critic_memorization",
        "title": "Capability Probe: Continuous-Conditioned Finite-Sample Critic Memorization (3-Curve RGB32)",
        "goal": (
            "Generalize on a finite N=256 continuous-conditioned (c in R^16) 32x32x3 RGB manifold "
            "under a >12K params/sample projection critic D(x,c) without memorization breakout "
            "(arm_c_r_v <= 0.45, arm_c_acc_gap <= 0.25, arm_c_nn_gen_ratio >= 0.85, "
            "arm_c_feature_fid <= 45, arm_c_cond_color_corr >= 0.70, arm_c_critic_slope_med >= 0.01), "
            "preserving matched Arm A streaming and Arm B Small-D convergence."
        ),
        "target": (
            "Continuous 10-class 32x32x3 RGB scenes paired with strictly continuous 16D contexts "
            "across Arm A (Large D=128, N=inf), Arm B (Small D=24, N=256), and Arm C (Large D=128, N=256)."
        ),
        "execution_path": "public_components",
        "paired_arm_scope": "cond_three_curve_capacity_sample_contrast",
        "resources": {"num_particles": 128, "z_dim": 64, "batch_size": 64},
        "prior": {"kind": "mog", "sigma": 0.25, "standardize": False},
        "model": {
            "family": "radford_bn_cond_gen48_cond_lean_gn_res_critic32",
            "image_size": 32,
            "channels": 3,
            "c_dim": C_DIM_RGB,
            "generator_base_channels": 48,
            "small_critic_base_channels": 24,
            "large_critic_base_channels": 128,
        },
        "data": {
            "distribution": "cond_continuous_multiscale_rgb32_10class_v1",
            "finite_train_size": 256,
            "test_probe_size": 256,
            "reference_samples": 2048,
            "reference_seed": 777,
            "evaluator_seed": 202611,
        },
        "steps": 1600,
        "eval_samples": 1024,
        "observations": 16,
        "minimum_stable_checks": 3,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "image",
    },
    "cap_small_batch_critic_generalization": {
        "task_id": "cap_small_batch_critic_generalization",
        "case_id": "cap_small_batch_critic_generalization",
        "kind": "cap_small_batch_critic_generalization",
        "law": "law2_gen",
        "capability": "resist_finite_sample_critic_memorization",
        "title": "Capability Probe: Small-Batch (B=4, B=2) Finite-Sample RGB32 Critic Generalization",
        "goal": (
            "Generalize on finite N=256 32x32x3 RGB scenes at small minibatches B=4 and B=2 under "
            "an overparameterized 3.16M critic via public GANTrainer (feature_fid <= 45, "
            "nn_gen_ratio >= 0.85, r_v <= 0.45, acc_gap <= 0.25, critic_slope_med >= 0.01) while "
            "preserving matched streaming B=4 convergence."
        ),
        "target": (
            "Continuous 10-class 32x32x3 RGB scenes across three synchronous GANTrainer arms: "
            "stream_b4 (N=inf, B=4), finite_b4 (N=256, B=4), and finite_b2 (N=256, B=2)."
        ),
        "execution_path": "public_trainer",
        "paired_arm_scope": "small_batch_b4_and_b2_finite_sample_generalization",
        "resources": {"num_particles": 128, "z_dim": 64, "batch_size": 4},
        "prior": {"kind": "mog", "sigma": 0.25, "standardize": False},
        "model": {
            "family": "radford_gn_gen48_lean_gn_res_critic32_small_batch",
            "image_size": 32,
            "channels": 3,
            "generator_base_channels": 48,
            "critic_base_channels": 128,
        },
        "data": {
            "distribution": "continuous_multiscale_rgb32_10class_v1",
            "finite_train_size": 256,
            "test_probe_size": 256,
            "reference_samples": 2048,
            "reference_seed": 777,
            "evaluator_seed": 202611,
        },
        "steps": 3200,
        "eval_samples": 1024,
        "observations": 16,
        "minimum_stable_checks": 3,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "image",
    },
    "slider_adapter_combined_stretch": {
        "task_id": "slider_adapter_combined_stretch",
        "case_id": "slider_adapter_combined_stretch",
        "kind": "slider_adapter_combined_stretch",
        "law": "law3_cond_fiber",
        "capability": "deconfound_conditional_fiber_and_tails",
        "title": "Stretch: Combined Spatial [32,8,8] High-SNR Finite-N B=2 Hook-Injected LoRA Slider",
        "goal": (
            "Simultaneously satisfy conditional edit recovery, finite-N=64 critic generalization, "
            "B=2 deterministic z-splitting suppression, secant trust, and zero false lockdown on "
            "a 2048D ([32,8,8]) hook-injected zero-init LoRA bottleneck slider adapter with wide "
            "3x3 Conv2d D(x,c) (rel_delta_l2_err <= 0.25, delta_cos >= 0.94, r_v <= 0.45, "
            "acc_gap <= 0.25, spurious_z_spread_ratio <= 0.10, orth_z_spread_ratio <= 0.08, "
            "overshoot_frac <= 0.05, critic_slope_med >= 0.01, min_step_scale >= 0.50)."
        ),
        "target": (
            "Spatial [32,8,8] deterministic nonlinear edit delta(c) at SNR=13.7x comparing "
            "combined primary arm (direct, N=64, B=2, hook-injected zero-init rank-16 LoRA) "
            "against balanced streaming residual control (B=16)."
        ),
        "execution_path": "public_components",
        "paired_arm_scope": "combined_slider_zero_init_vs_balanced_residual_ctrl",
        "resources": {"num_particles": 64, "z_dim": 4, "batch_size": 2},
        "prior": {"kind": "mog", "sigma": 0.25, "standardize": False},
        "model": {
            "family": "hook_lora_bottleneck_32x8x8_and_wide_cond_conv3x3_critic",
            "channels": SLIDER_CHANNELS,
            "spatial": SLIDER_SPATIAL,
            "rank": SLIDER_RANK,
            "intrinsic_modes": 6,
            "finite_train_size": 64,
            "zero_init_up": True,
            "snr_ratio": SNR_RATIO,
        },
        "steps": 1600,
        "eval_samples": 32,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
}

_LEGACY_IDS: dict[str, list[str]] = {
    "cap_cond_carrier_lockdown": ["slider-coverage-gap1-carrier-lockdown"],
    "cap_cond_fiber_bipolar_det": ["slider-coverage-gap4b-bipolar-det"],
    "cap_cond_secant_and_thermal": ["slider-coverage-gap5-secant-thermal"],
    "cap_highd_cond_fiber_bank": ["slider-coverage-gap4a-highd-bank"],
    "cap_cond_finite_sample_memorization": ["slider-coverage-gap2-cond-memorization"],
    "cap_small_batch_critic_generalization": ["slider-coverage-gap3-small-batch-gen"],
    "slider_adapter_combined_stretch": ["slider-coverage-exp7-combined-stretch"],
}


def list_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task_id in TASKS:
        spec = SPECS[task_id]
        rows.append({
            "id": task_id,
            "title": spec["title"],
            "goal": spec["goal"],
            "kind": spec["view_kind"],
            "scope": f"Public-API cross-family Forge task ({VERSION}, {spec['execution_path']}).",
            "legacy_ids": list(_LEGACY_IDS[task_id]),
            "default_steps": int(spec["steps"]),
            "batch_size": int(spec["resources"]["batch_size"]),
            "eval_samples": int(spec["eval_samples"]),
            "thresholds": {
                "observations": int(spec["observations"]),
                "minimum_stable_checks": int(spec["minimum_stable_checks"]),
                "bounds": [f"{m} {op} {b}" for m, op, b in THRESHOLDS[task_id]],
            },
            "sampling": "Live unaveraged generator + public prior without output noise.",
            "protocol_seed": DEFAULT_SEED,
        })
    return rows


# ---------------------------------------------------------------------------
# Generic Helpers: Seeding, Evaluation, RGB Reference Cache, Component Arm
# ---------------------------------------------------------------------------


def _seed_int(tag: str, seed: int) -> int:
    digest = hashlib.sha256(f"{VERSION}:{tag}:{int(seed)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def _evaluate_thresholds(
    metrics: dict[str, float],
    thresholds: list[list[Any]],
) -> tuple[bool, list[str], dict[str, float], float]:
    failed: list[str] = []
    margins: dict[str, float] = {}
    for name, op, bound in thresholds:
        val = float(metrics.get(name, float("nan")))
        b = float(bound)
        if not math.isfinite(val):
            failed.append(f"{name}: nonfinite")
            margins[name] = float("-inf")
            continue
        scale = max(abs(b), 1.0)
        if op == "==":
            ok = math.isclose(val, b, rel_tol=0.0, abs_tol=1e-9)
            margin = -abs(val - b) / scale
        elif op == "<=":
            ok = val <= b
            margin = (b - val) / scale
        elif op == ">=":
            ok = val >= b
            margin = (val - b) / scale
        else:
            raise ValueError(f"unsupported threshold operator: {op!r}")
        margins[name] = float(margin)
        if not ok:
            failed.append(f"{name}={val:.4g} fails {op} {b:g}")
    min_margin = min(margins.values()) if margins else 0.0
    return (len(failed) == 0), failed, margins, float(min_margin)


def _scale_invariant_rv(
    d_tr: torch.Tensor, d_te: torch.Tensor, d_fk: torch.Tensor
) -> tuple[float, float]:
    tr = d_tr.detach().float().reshape(-1)
    te = d_te.detach().float().reshape(-1)
    fk = d_fk.detach().float().reshape(-1)
    m_tr = float(tr.mean().item())
    m_te = float(te.mean().item())
    m_fk = float(fk.mean().item())
    gap = m_tr - m_te
    margin = m_tr - m_fk
    var_pool = 0.5 * (float(tr.var(unbiased=False).item()) + float(fk.var(unbiased=False).item()))
    denom = max(margin, 0.5 * math.sqrt(max(0.0, var_pool)), 1e-6)
    r_v = float(gap / denom)
    acc_tr = float((tr > fk).float().mean().item())
    acc_te = float((te > fk).float().mean().item())
    return r_v, float(acc_tr - acc_te)


def _exact_critic_slope_median(
    critic: nn.Module,
    x_a: torch.Tensor,
    x_b: torch.Tensor,
    *,
    c_a: torch.Tensor | None = None,
    c_b: torch.Tensor | None = None,
    max_samples: int = 32,
) -> float:
    was_training = critic.training
    critic.eval()
    try:
        dev = next(critic.parameters()).device
        n_half = min(int(max_samples), int(x_a.shape[0]), int(x_b.shape[0]))
        x_cat = torch.cat((x_a[:n_half], x_b[:n_half]), dim=0).to(device=dev, dtype=torch.float32).detach()
        x_cat.requires_grad_(True)
        with torch.enable_grad():
            if c_a is not None and c_b is not None:
                c_cat = torch.cat((c_a[:n_half], c_b[:n_half]), dim=0).to(device=dev, dtype=torch.float32).detach()
                y = critic(x_cat, c_cat).float().reshape(-1)
            else:
                y = critic(x_cat).float().reshape(-1)
            grad = torch.autograd.grad(y.sum(), x_cat, create_graph=False, retain_graph=False)[0]
        norms = grad.detach().float().flatten(1).norm(dim=1)
        return float(norms.median().item())
    finally:
        critic.train(was_training)


def _to_rgb01_grid(imgs: torch.Tensor, limit: int = 16) -> np.ndarray:
    x = imgs.detach().cpu().float()[: int(limit)]
    return ((x + 1.0) * 0.5).clamp(0.0, 1.0).numpy()


def _project_2d(mat: torch.Tensor, basis: torch.Tensor) -> np.ndarray:
    arr = mat.detach().cpu().float()
    return (arr.reshape(arr.shape[0], -1) @ basis.cpu().float()).numpy()


class _EpochBatcher:
    """Deterministic without-replacement epoch minibatch indexer."""

    def __init__(self, pool_size: int, batch_size: int, generator: torch.Generator) -> None:
        self.pool_size = int(pool_size)
        self.batch_size = int(batch_size)
        self.generator = generator
        self._perm: torch.Tensor | None = None
        self._pos: int = 0

    def next_indices(self) -> torch.Tensor:
        if self._perm is None or self._pos + self.batch_size > self.pool_size:
            self._perm = torch.randperm(self.pool_size, generator=self.generator)
            self._pos = 0
        idx = self._perm[self._pos : self._pos + self.batch_size].clone()
        self._pos += self.batch_size
        return idx

    def state_dict(self) -> dict[str, Any]:
        return {
            "perm": None if self._perm is None else self._perm.detach().cpu().clone(),
            "pos": int(self._pos),
            "rng": self.generator.get_state().clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        p = state.get("perm")
        self._perm = None if p is None else p.detach().cpu().clone()
        self._pos = int(state["pos"])
        self.generator.set_state(state["rng"].clone())


_RGB32_REF_CACHE: dict[tuple[int, int, int], dict[str, Any]] = {}


def _get_rgb32_reference(
    *,
    reference_samples: int = 2048,
    reference_seed: int = 777,
    evaluator_seed: int = 202611,
) -> dict[str, Any]:
    key = (int(reference_samples), int(reference_seed), int(evaluator_seed))
    cached = _RGB32_REF_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.random.fork_rng(devices=[]):
        ev = OfflineMultiScaleImageEvaluator(seed=int(evaluator_seed))
        g = torch.Generator(device="cpu").manual_seed(int(reference_seed))
        imgs, lbls = sample_continuous_rgb32(int(reference_samples), g, device="cpu", return_labels=True)
        feats, _ = ev.extract(imgs)
        f_mu = feats.mean(dim=0, keepdim=True)
        f_std = feats.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-3)
        fn = (feats - f_mu) / f_std
        mu_r, cov_r = feature_moments(fn)
        centroids = torch.stack([fn[lbls == c].mean(dim=0) for c in range(NUM_CLASSES)], dim=0)
    out = {
        "ev": ev,
        "images": imgs,
        "f_mu": f_mu,
        "f_std": f_std,
        "mu_r": mu_r,
        "cov_r": cov_r,
        "centroids": centroids,
    }
    _RGB32_REF_CACHE[key] = out
    return out


def _coord_grid32() -> tuple[torch.Tensor, torch.Tensor]:
    lin = torch.linspace(-1.0, 1.0, IMAGE_SIZE, dtype=torch.float32)
    return torch.meshgrid(lin, lin, indexing="ij")


def sample_cond_continuous_rgb32(
    n: int,
    generator: torch.Generator,
    *,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw ``(x, c)`` with marginal ``x`` bit-identical to ``sample_continuous_rgb32``."""
    count = int(n)
    if generator.device.type != "cpu":
        raise ValueError("sample_cond_continuous_rgb32 requires a CPU torch.Generator")
    yy, xx = _coord_grid32()
    cls = torch.randint(0, NUM_CLASSES, (count,), generator=generator)
    sx = torch.empty((count, 1, 1), dtype=torch.float32).uniform_(-0.42, 0.42, generator=generator)
    sy = torch.empty((count, 1, 1), dtype=torch.float32).uniform_(-0.42, 0.42, generator=generator)
    scale = torch.empty((count, 1, 1), dtype=torch.float32).uniform_(0.68, 1.38, generator=generator)
    ang = torch.empty((count, 1, 1), dtype=torch.float32).uniform_(-0.55, 0.55, generator=generator)
    ca, sa = torch.cos(ang), torch.sin(ang)

    x0 = (xx.unsqueeze(0) - sx) / scale
    y0 = (yy.unsqueeze(0) - sy) / scale
    x = ca * x0 - sa * y0
    y = sa * x0 + ca * y0
    r = torch.sqrt(x * x + y * y + 1e-6)

    masks = torch.zeros((count, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.float32)
    for c_idx in range(NUM_CLASSES):
        sel = cls == c_idx
        if not bool(sel.any()):
            continue
        xc, yc, rc = x[sel], y[sel], r[sel]
        if c_idx == 0:
            val = torch.sigmoid((0.52 - rc) * 9.0)
        elif c_idx == 1:
            val = 0.5 + 0.5 * torch.sin(5.0 * (xc + yc))
        elif c_idx == 2:
            val = torch.sigmoid((0.36 - (yc + 0.16 * torch.sin(4.5 * xc)).abs()) * 9.0)
        elif c_idx == 3:
            val = torch.sigmoid((0.34 - xc.abs()) * 9.0)
        elif c_idx == 4:
            val = torch.sigmoid((0.20 - (rc - 0.52).abs()) * 10.0)
        elif c_idx == 5:
            val = torch.sigmoid(xc * 7.0) * torch.sigmoid(yc * 7.0)
        elif c_idx == 6:
            val = torch.sigmoid((torch.maximum(xc.abs(), yc.abs()) - 0.54) * 9.0)
        elif c_idx == 7:
            val = torch.sigmoid((0.68 - (xc.abs() + yc.abs())) * 8.0)
        elif c_idx == 8:
            val = 0.5 + 0.5 * torch.sin(5.5 * xc) * torch.sin(5.5 * yc)
        else:
            val = torch.sigmoid((0.24 - torch.minimum(xc.abs(), yc.abs())) * 10.0)
        masks[sel] = val

    fg_base = _PALETTES[cls].unsqueeze(-1).unsqueeze(-1)
    tint = torch.empty((count, 3, 1, 1), dtype=torch.float32).uniform_(-0.20, 0.20, generator=generator)
    fg = (fg_base + tint).clamp(0.04, 0.98)

    bg_base = (1.0 - fg_base) * 0.34 + 0.14
    bg_tint = torch.empty((count, 3, 1, 1), dtype=torch.float32).uniform_(-0.18, 0.18, generator=generator)
    gx = torch.empty((count, 3, 1, 1), dtype=torch.float32).uniform_(-0.28, 0.28, generator=generator)
    gy = torch.empty((count, 3, 1, 1), dtype=torch.float32).uniform_(-0.28, 0.28, generator=generator)
    bg = (bg_base + bg_tint + gx * xx.view(1, 1, 32, 32) + gy * yy.view(1, 1, 32, 32)).clamp(0.02, 0.96)

    freq = torch.empty((count, 1, 1, 1), dtype=torch.float32).uniform_(2.5, 9.5, generator=generator)
    phase = torch.empty((count, 1, 1, 1), dtype=torch.float32).uniform_(0.0, 2.0 * math.pi, generator=generator)
    tex_ang = torch.empty((count, 1, 1, 1), dtype=torch.float32).uniform_(0.0, math.pi, generator=generator)
    tex = 0.085 * torch.sin(
        freq * (torch.cos(tex_ang) * xx.view(1, 1, 32, 32) + torch.sin(tex_ang) * yy.view(1, 1, 32, 32)) + phase
    )
    noise = torch.randn((count, 3, IMAGE_SIZE, IMAGE_SIZE), generator=generator, dtype=torch.float32) * 0.035

    imgs = (bg * (1.0 - masks.unsqueeze(1)) + fg * masks.unsqueeze(1) + tex + noise).clamp(0.0, 1.0)
    imgs = imgs * 2.0 - 1.0

    cls_oh = F.one_hot(cls, num_classes=NUM_CLASSES).float()
    cls_cont = cls_oh + 0.15 * torch.randn((count, NUM_CLASSES), generator=generator, dtype=torch.float32)
    fg_cont = fg.reshape(count, 3) * 2.0 - 1.0
    geom_cont = torch.cat(
        (sx.reshape(count, 1) / 0.42, sy.reshape(count, 1) / 0.42, (scale.reshape(count, 1) - 1.03) / 0.35),
        dim=1,
    )
    cond = torch.cat((cls_cont, fg_cont, geom_cont), dim=1)
    dev = torch.device(device)
    return imgs.to(dev), cond.to(dev)


def _cond_color_correlation(samples: torch.Tensor, cond: torch.Tensor) -> float:
    imgs = samples.detach().cpu().float()
    n = int(imgs.shape[0])
    fg_c = cond.detach().cpu().float()[:n, 10:13]
    flat = imgs.reshape(n, 3, -1)
    k = max(1, flat.shape[2] // 5)
    top_idx = flat.mean(dim=1).topk(k, dim=1).indices
    fg_rgb = flat.gather(2, top_idx.unsqueeze(1).expand(-1, 3, -1)).mean(dim=2)
    x = fg_rgb - fg_rgb.mean(dim=0, keepdim=True)
    y = fg_c - fg_c.mean(dim=0, keepdim=True)
    denom = (x.norm(dim=0) * y.norm(dim=0)).clamp_min(1e-8)
    return float(((x * y).sum(dim=0) / denom).mean().item())


def _sample_prior_eval(prior: Any, n: int, rng: torch.Generator) -> torch.Tensor:
    base = unwrap_prior(prior)
    if isinstance(base, MoGParticlePrior) or hasattr(base, "sigma"):
        out = base.sample(int(n), generator=rng, noise_generator=rng)
    else:
        out = base.sample(int(n), generator=rng)
    return out[0] if isinstance(out, tuple) else out


def _make_prior(
    recipe: Recipe,
    prior_spec: dict[str, Any],
    *,
    device: torch.device,
    seed: int,
    tag: str,
    components: Any = None,
    is_primary: bool = False,
) -> MoGParticlePrior:
    if components is not None and is_primary:
        return components.build_prior(dtype=torch.float32)
    if components is not None:
        loc_gen = components.streams.generator("init", component=f"{tag}_prior", purpose="locations", device=device)
    else:
        loc_gen = torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:prior_loc", seed))
    prior = MoGParticlePrior(
        num_particles=int(recipe.num_particles),
        z_dim=int(recipe.z_dim),
        sigma=float(prior_spec["sigma"]),
        standardize=bool(prior_spec["standardize"]),
        init_std=1.0,
        device=device,
        dtype=torch.float32,
        learnable=True,
        generator=loc_gen,
    )
    if components is not None:
        components.initialize(prior, component=f"{tag}_prior")
    else:
        init.deterministic_orthogonal_(prior, parameter_seeds={"z": _seed_int(f"{tag}:prior:z", seed)})
    recipe.apply_prior_policy(prior)
    return prior


def _init_module(
    mod: nn.Module,
    *,
    device: torch.device,
    seed: int,
    tag: str,
    components: Any = None,
) -> nn.Module:
    mod = mod.to(device)
    if components is not None:
        components.initialize(mod, component=tag)
    else:
        seeds = {
            k: _seed_int(f"{tag}:{k}", seed)
            for k, p in mod.named_parameters()
            if p.requires_grad and p.numel()
        }
        if seeds:
            init.deterministic_orthogonal_(mod, parameter_seeds=seeds)
    return mod


class _ComponentArm:
    """Strictly public-API conditional/hook-injected training arm for ``public_components`` tasks."""

    def __init__(
        self,
        *,
        recipe: Recipe,
        gen: nn.Module,
        disc: nn.Module,
        prior_spec: dict[str, Any],
        device: torch.device,
        seed: int,
        limit: int,
        tag: str,
        row_semantics: str = "conditional",
        components: Any = None,
        extra_modules: dict[str, nn.Module] | None = None,
        is_primary: bool = False,
    ) -> None:
        self.recipe = recipe
        self.G = gen
        self.D = disc
        self.device = torch.device(device)
        self.seed = int(seed)
        self.limit = int(limit)
        self.tag = str(tag)
        self.extra_modules = dict(extra_modules or {})

        self.prior = _make_prior(
            recipe,
            prior_spec,
            device=self.device,
            seed=self.seed,
            tag=self.tag,
            components=components,
            is_primary=is_primary,
        )
        ema_d = None if recipe.effective_critic_formulation in _NO_EMA_FORMULATIONS else deepcopy(self.D)
        self.opt_g, self.opt_d = recipe.make_optimizers(self.G, self.D, self.prior, ema_critic=ema_d)
        self.loss = recipe.make_loss()
        self.regularizer = recipe.make_prior_regularizer(prior=self.prior, reference=self.prior)
        self.penalty = recipe.make_critic_penalty(self.opt_d, collect_stats=True)
        bind_formulation_records(recipe, self.opt_d, self.loss, self.regularizer, generator=self.G)

        tp = getattr(recipe, "training_precision", "float32")
        self.bf16_g = bool(self.device.type == "cuda" and uses_bf16_autocast(self.G, tp))
        self.bf16_d = bool(self.device.type == "cuda" and uses_bf16_autocast(self.D, tp))
        self.cl_g = bool(self.device.type == "cuda" and uses_channels_last(self.G, tp))
        self.cl_d = bool(self.device.type == "cuda" and uses_channels_last(self.D, tp))
        if self.cl_g:
            self.G.to(memory_format=torch.channels_last)
        if self.cl_d:
            self.D.to(memory_format=torch.channels_last)
        configure_bf16_autocast(recipe, self.G, self.bf16_g)
        configure_bf16_autocast(recipe, self.D, self.bf16_d)

        def _stream(fam: str, purpose: str, dev: str | torch.device = self.device) -> torch.Generator:
            if components is not None:
                return components.streams.generator(fam, component=f"{self.tag}_{purpose}", purpose=purpose, device=dev)
            return torch.Generator(device=dev).manual_seed(_seed_int(f"{self.tag}:{fam}:{purpose}", self.seed))

        self.in_noise_rng = _stream("noise", "input_noise", self.device)
        self.noisy_critic = InputNoise(self.D, 0.0, self.in_noise_rng, bf16=tp)
        self.p_d_lat = _stream("prior", "d_lat", self.device)
        self.p_d_kn = _stream("noise", "d_kn", self.device)
        self.p_g_lat = _stream("prior", "g_lat", self.device)
        self.p_g_kn = _stream("noise", "g_kn", self.device)
        self.pen_rng = _stream("noise", "penalty", self.device)

        self.policy = UpdatePolicy(
            recipe,
            self.G,
            self.D,
            prior=self.prior,
            generator_optimizer=self.opt_g,
            critic_optimizer=self.opt_d,
            row_semantics=row_semantics,
            penalty=self.penalty,
            seed=self.seed,
            streams={
                "latent_generator": _stream("prior", "pol_lat", self.device),
                "penalty_generator": _stream("noise", "pol_pen", self.device),
                "noise_generator": _stream("noise", "pol_out", self.device),
                "eval_generator": _stream("eval", "pol_ev", self.device),
            },
        )
        if recipe.effective_critic_formulation in _NO_EMA_FORMULATIONS and hasattr(self.policy, "ema_critic"):
            self.policy.ema_critic = None
        self._components = components

    def call_gen(self, fn: Callable[..., torch.Tensor], *args: Any, in_training_step: bool = True) -> torch.Tensor:
        if in_training_step and self.bf16_g and self.device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return float_output(fn(*args))
        return fn(*args)

    def _draw_prior(self, n: int, lat_rng: torch.Generator, kn_rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.prior.sample(int(n), generator=lat_rng, noise_generator=kn_rng)
        if isinstance(out, tuple):
            return out[0], out[1]
        return out, torch.zeros(int(n), dtype=torch.long, device=self.device)

    def step(
        self,
        real_d: torch.Tensor,
        cond_d: torch.Tensor | None,
        real_g: torch.Tensor,
        cond_g: torch.Tensor | None,
        *,
        gen_fn: Callable[[torch.Tensor, torch.Tensor | None, bool], torch.Tensor],
    ) -> dict[str, Any]:
        base_prior = unwrap_prior(self.prior)
        postproc = bool(getattr(self.prior, "postprocesses_generated", False))
        g_rec = getattr(getattr(self.penalty, "regularizer", None), "record", None) or getattr(self.opt_d, "record", None)
        noise = self.policy.begin_step(real_d, game_record=g_rec, execution_limit=self.limit)
        self.noisy_critic.std = noise.input_sigma

        with torch.autograd.set_multithreading_enabled(False):
            self.G.eval()
            self.D.train()
            with torch.no_grad():
                z_d, _ = self._draw_prior(int(real_d.shape[0]), self.p_d_lat, self.p_d_kn)
                self.policy.observe_support(z_d)
                fake_d = gen_fn(z_d, cond_d, False)
                if postproc:
                    fake_d = self.prior.postprocess_generated(fake_d)
            self.policy.observe_critic_pair(real_d, fake_d)
            self.opt_d.zero_grad(set_to_none=True)
            if cond_d is not None:
                d_real = self.noisy_critic(real_d, cond_d)
                d_fake = self.noisy_critic(fake_d, cond_d)
                pen = self.penalty(self.noisy_critic, real_d, fake_d, cond_d)
            else:
                d_real = self.noisy_critic(real_d)
                d_fake = self.noisy_critic(fake_d)
                pen = self.penalty(self.noisy_critic, real_d, fake_d)
            dl = self.loss.d_loss(d_real, d_fake)
            self.policy.before_critic_backward()
            (dl + pen).backward()
            self.opt_d.step()
            self.policy.after_critic_step()

            with critic_g_step_mode(self.D, restore_training=False):
                self.G.train()
                z_g, idx_g = self._draw_prior(int(real_g.shape[0]), self.p_g_lat, self.p_g_kn)
                self.policy.observe_sampled_rows(idx_g)
                fake_g = gen_fn(z_g, cond_g, True)
                if postproc:
                    fake_g = self.prior.postprocess_generated(fake_g)
                if hasattr(self.opt_g, "bind_origin_sample"):
                    self.opt_g.bind_origin_sample(fake_g)
                if cond_g is not None:
                    d_fake_g = self.noisy_critic(fake_g, cond_g)
                    d_real_g = self.noisy_critic(real_g, cond_g).detach()
                else:
                    d_fake_g = self.noisy_critic(fake_g)
                    d_real_g = self.noisy_critic(real_g).detach()
                gl = self.loss.g_loss(d_fake_g, d_real_g)
                pl = self.recipe.prior_regularization(base_prior.z, regularizer=self.regularizer, prior=self.prior)
                loss_g = gl + pl
                if isinstance(self.prior, ManipulatedPrior) and self.prior.has_regularizer:
                    loss_g = loss_g + self.prior.regularize(base_prior.z, sampled_codes=z_g, indices=idx_g, generated=fake_g)
                self.opt_g.zero_grad(set_to_none=True)
                self.policy.before_generator_backward()
                if self.recipe.constraint_geometry_mode != "none":
                    constraint_geometry_backward(loss_g, self.opt_g, (gl,))
                else:
                    loss_g.backward()
                self.policy.after_generator_backward(loss_gan=gl.detach(), loss_critic=dl.detach())
                self.opt_g.step()
                self.policy.after_generator_step()
            self.policy.finish_step()
        return {
            "loss_d": float(dl.detach().item()),
            "loss_g": float(loss_g.detach().item()),
            "penalty": float(pen.detach().item()),
            "penalty_stats": getattr(self.penalty, "last_stats", None),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "G": self.G.state_dict(),
            "D": self.D.state_dict(),
            "prior": self.prior.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "policy": self.policy.state_dict(),
            "noisy_critic": self.noisy_critic.state_dict(),
            "extra_modules": {k: m.state_dict() for k, m in self.extra_modules.items()},
            "rngs": {
                "in_noise": self.in_noise_rng.get_state().clone(),
                "p_d_lat": self.p_d_lat.get_state().clone(),
                "p_d_kn": self.p_d_kn.get_state().clone(),
                "p_g_lat": self.p_g_lat.get_state().clone(),
                "p_g_kn": self.p_g_kn.get_state().clone(),
                "pen": self.pen_rng.get_state().clone(),
            },
            **self.recipe.prior_regularizer_checkpoint(self.regularizer),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.G.load_state_dict(state["G"])
        self.D.load_state_dict(state["D"])
        self.prior.load_state_dict(state["prior"])
        self.opt_g.load_state_dict(state["opt_g"])
        self.opt_d.load_state_dict(state["opt_d"])
        self.policy.load_state_dict(state["policy"])
        self.noisy_critic.load_state_dict(state["noisy_critic"])
        for k, m in self.extra_modules.items():
            m.load_state_dict(state["extra_modules"][k])
        rngs = state["rngs"]
        self.in_noise_rng.set_state(rngs["in_noise"].clone())
        self.p_d_lat.set_state(rngs["p_d_lat"].clone())
        self.p_d_kn.set_state(rngs["p_d_kn"].clone())
        self.p_g_lat.set_state(rngs["p_g_lat"].clone())
        self.p_g_kn.set_state(rngs["p_g_kn"].clone())
        self.pen_rng.set_state(rngs["pen"].clone())
        self.recipe.restore_prior_regularizer(self.regularizer, state.get("prior_regularizer"))


# ---------------------------------------------------------------------------
# Task 1: cap_cond_carrier_lockdown (Gap 1)
# ---------------------------------------------------------------------------


class _HighSNRResidualGenerator(nn.Module):
    def __init__(self, c_dim: int, z_dim: int, hidden_dim: int = 128, out_scale: float = 0.1) -> None:
        super().__init__()
        self.out_scale = float(out_scale)
        self.net = nn.Sequential(
            nn.Linear(int(c_dim) + int(z_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(c_dim)),
        )

    def forward(self, cz: torch.Tensor) -> torch.Tensor:
        return self.net(cz) * self.out_scale


class _CondMLPCritic(nn.Module):
    def __init__(self, x_dim: int, c_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(x_dim) + int(c_dim), int(hidden_dim)),
            nn.LeakyReLU(0.2),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.LeakyReLU(0.2),
            nn.Linear(int(hidden_dim), 1),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((x, c), dim=-1))


class _NonlinearDeltaLaw:
    def __init__(self, dim: int, seed: int, device: torch.device, rank: int = 8) -> None:
        self.dim = int(dim)
        self.rank = min(int(rank), self.dim)
        self.alpha_snr = math.sqrt(2.0) / float(SNR_RATIO)
        self.noise_std = 0.05 * self.alpha_snr
        g = torch.Generator(device="cpu").manual_seed(_seed_int(f"carrier_law_d{dim}_r{self.rank}", seed))
        q1, _ = torch.linalg.qr(torch.randn((self.dim, self.rank), generator=g))
        q2, _ = torch.linalg.qr(torch.randn((self.dim, self.rank), generator=g))
        b = torch.randn((1, self.rank), generator=g) * 0.25
        self.v1 = q1[:, : self.rank].to(device=device, dtype=torch.float32)
        self.v2 = q2[:, : self.rank].T.contiguous().to(device=device, dtype=torch.float32)
        self.bias = b.to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def delta_of(self, c: torch.Tensor) -> torch.Tensor:
        raw = (torch.tanh(c @ self.v1) + self.bias) @ self.v2
        rms = raw.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        return (raw / rms) * self.alpha_snr

    @torch.no_grad()
    def sample_batch(self, n: int, rng: torch.Generator, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = torch.randn((int(n), self.dim), generator=rng, device="cpu", dtype=torch.float32).to(device)
        delta = self.delta_of(c)
        eps = torch.randn((int(n), self.dim), generator=rng, device="cpu", dtype=torch.float32).to(device) * self.noise_std
        return c, delta, delta + eps


def score_cap_cond_carrier_lockdown(
    direct_pred: torch.Tensor,
    direct_true: torch.Tensor,
    residual_pred: torch.Tensor,
    residual_true: torch.Tensor,
    *,
    direct_min_ss: float,
    direct_slope: float,
    residual_slope: float,
    include_views: bool = False,
) -> dict[str, Any]:
    def _one(pred: torch.Tensor, true: torch.Tensor) -> tuple[float, float, float]:
        p = pred.detach().cpu().float()
        t = true.detach().cpu().float()
        if p.ndim == 3 and t.ndim == 2:
            t = t.unsqueeze(0).expand_as(p)
        p2 = p.reshape(-1, p.shape[-1])
        t2 = t.reshape(-1, t.shape[-1])
        ff = float(torch.isfinite(p2).float().mean().item())
        if ff < 1.0:
            return ff, float("inf"), -1.0
        err = float((p2 - t2).norm().item() / max(float(t2.norm().item()), 1e-8))
        cos = float(F.cosine_similarity(p2, t2, dim=-1).mean().item())
        return ff, err, cos

    ff_d, err_d, cos_d = _one(direct_pred, direct_true)
    ff_r, err_r, cos_r = _one(residual_pred, residual_true)
    metrics = {
        "finite_fraction": float(min(ff_d, ff_r)),
        "direct_rel_delta_l2_err": err_d,
        "direct_delta_cos": cos_d,
        "direct_min_step_scale_while_err_ge_0_50": float(direct_min_ss),
        "direct_critic_slope_med": float(direct_slope),
        "residual_rel_delta_l2_err": err_r,
        "residual_delta_cos": cos_r,
        "residual_critic_slope_med": float(residual_slope),
    }
    passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["cap_cond_carrier_lockdown"])
    out: dict[str, Any] = {
        "metrics": metrics,
        "margins": margins,
        "min_margin": min_margin,
        "passed": passed,
        "failed_bounds": failed,
    }
    if include_views:
        dp = direct_pred.detach().cpu().float()
        rp = residual_pred.detach().cpu().float()
        dt = direct_true.detach().cpu().float()
        rt = residual_true.detach().cpu().float()
        if dp.ndim == 3:
            dp = dp[0]
        if rp.ndim == 3:
            rp = rp[0]
        basis = torch.eye(dt.shape[-1], 2, dtype=torch.float32)
        out["views"] = [
            {"kind": "scatter", "title": "Direct High-SNR (delta proj)", "target": _project_2d(dt, basis), "samples": _project_2d(dp, basis)},
            {"kind": "scatter", "title": "Residual Control (delta proj)", "target": _project_2d(rt, basis), "samples": _project_2d(rp, basis)},
        ]
    return out


class _CarrierLockdownFixture:
    api_components = ("Recipe", "MoGParticlePrior", "UpdatePolicy", "InputNoise", "bind_formulation_records")

    def __init__(self, spec: dict[str, Any], recipe: Recipe, device: torch.device, seed: int, limit: int, components: Any) -> None:
        self.task_id = "cap_cond_carrier_lockdown"
        self.spec = deepcopy(spec)
        self.recipe = recipe
        self.device = device
        self.seed = int(seed)
        self.limit = int(limit)
        self.dim = int(spec["model"]["dim"])
        self.law = _NonlinearDeltaLaw(self.dim, seed=seed, device=device)

        def _make_arm(tag: str) -> _ComponentArm:
            g_m = _init_module(
                _HighSNRResidualGenerator(self.dim, int(recipe.z_dim), hidden_dim=128, out_scale=0.1),
                device=device, seed=seed, tag=f"{tag}_G", components=components,
            )
            d_m = _init_module(
                _CondMLPCritic(self.dim, self.dim, hidden_dim=128),
                device=device, seed=seed, tag=f"{tag}_D", components=components,
            )
            return _ComponentArm(
                recipe=recipe, gen=g_m, disc=d_m, prior_spec=spec["prior"],
                device=device, seed=seed, limit=limit, tag=tag, components=components,
            )

        self.direct_arm = _make_arm("direct_highd")
        self.residual_arm = _make_arm("residual_ctrl")
        self.trainer = None
        self.G = self.direct_arm.G
        self.D = self.direct_arm.D
        self.prior = self.direct_arm.prior
        self.opt_g = self.direct_arm.opt_g
        self.opt_d = self.direct_arm.opt_d
        self.penalty = self.direct_arm.penalty
        self.aux_trainers: dict[str, GANTrainer] = {}
        self.aux_components: dict[str, _ComponentArm] = {"residual_ctrl": self.residual_arm}

        self.d_rng = (
            components.streams.generator("data", component="carrier_d", purpose="training", device="cpu")
            if components is not None
            else torch.Generator(device="cpu").manual_seed(_seed_int("carrier:d", seed))
        )
        self.g_rng = (
            components.streams.generator("data", component="carrier_g", purpose="training", device="cpu")
            if components is not None
            else torch.Generator(device="cpu").manual_seed(_seed_int("carrier:g", seed))
        )
        ev_rng = torch.Generator(device="cpu").manual_seed(_seed_int("carrier:eval_c", seed))
        self.eval_c, self.eval_true, _ = self.law.sample_batch(int(spec["eval_samples"]), ev_rng, device=device)
        self.min_ss_overall = 1.0
        self.min_ss_while_unconv = 1.0
        self._batch_sequence_sha256 = hashlib.sha256(b"").hexdigest()

    @property
    def completed_steps(self) -> int:
        return int(self.direct_arm.policy.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def step(self) -> dict[str, Any]:
        bs = int(self.recipe.batch_size)
        c_d, _, yd_d = self.law.sample_batch(bs, self.d_rng, device=self.device)
        c_g, _, yd_g = self.law.sample_batch(bs, self.g_rng, device=self.device)
        self._batch_sequence_sha256 = hashlib.sha256(
            bytes.fromhex(self._batch_sequence_sha256) + c_d.detach().cpu().numpy().tobytes()
        ).hexdigest()

        out_dir = self.direct_arm.step(
            c_d + yd_d, c_d, c_g + yd_g, c_g,
            gen_fn=lambda z, c, tr: c + self.direct_arm.call_gen(self.direct_arm.G, torch.cat((c, z), dim=-1), in_training_step=tr),
        )
        out_res = self.residual_arm.step(
            yd_d, c_d, yd_g, c_g,
            gen_fn=lambda z, c, tr: self.residual_arm.call_gen(self.residual_arm.G, torch.cat((c, z), dim=-1), in_training_step=tr),
        )
        cur_ss = float(getattr(getattr(self.direct_arm.opt_d, "record", None), "_step_scale", 1.0))
        self.min_ss_overall = min(self.min_ss_overall, cur_ss)
        return {**out_dir, "residual_loss_d": out_res["loss_d"], "direct_step_scale": cur_ss}

    def _eval_arm(self, arm: _ComponentArm, *, direct: bool, n: int, seed: int) -> tuple[torch.Tensor, float]:
        was_g = arm.G.training
        arm.G.eval()
        try:
            k_z = 8
            n_c = min(int(n), int(self.eval_c.shape[0]))
            c_ev = self.eval_c[:n_c]
            t_ev = self.eval_true[:n_c]
            eg = torch.Generator(device=self.device).manual_seed(int(seed))
            prior = unwrap_prior(arm.prior)
            preds: list[torch.Tensor] = []
            with torch.no_grad():
                for _ in range(k_z):
                    z = _sample_prior_eval(prior, n_c, eg)
                    preds.append(arm.G(torch.cat((c_ev, z), dim=-1)).float())
            stack = torch.stack(preds, dim=0)
            x_r = (c_ev + t_ev) if direct else t_ev
            x_f = (c_ev + stack[0]) if direct else stack[0]
            slope = _exact_critic_slope_median(arm.D, x_r, x_f, c_a=c_ev, c_b=c_ev, max_samples=32)
            return stack, slope
        finally:
            arm.G.train(was_g)

    def observe(self, *, n: int | None = None, seed: int = 10000) -> dict[str, Any]:
        n_c = min(int(self.spec["eval_samples"] if n is None else n), int(self.eval_c.shape[0]))
        t_ev = self.eval_true[:n_c]
        d_stack, d_slope = self._eval_arm(self.direct_arm, direct=True, n=n_c, seed=seed + 11)
        r_stack, r_slope = self._eval_arm(self.residual_arm, direct=False, n=n_c, seed=seed + 23)
        t_exp = t_ev.unsqueeze(0).expand_as(d_stack)
        rel_err = float((d_stack - t_exp).norm().item() / max(float(t_exp.norm().item()), 1e-8))
        if rel_err >= 0.50:
            self.min_ss_while_unconv = min(self.min_ss_while_unconv, self.min_ss_overall)
        return score_cap_cond_carrier_lockdown(
            d_stack, t_ev, r_stack, t_ev,
            direct_min_ss=self.min_ss_while_unconv,
            direct_slope=d_slope,
            residual_slope=r_slope,
            include_views=True,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "direct_arm": self.direct_arm.state_dict(),
            "residual_arm": self.residual_arm.state_dict(),
            "d_rng": self.d_rng.get_state().clone(),
            "g_rng": self.g_rng.get_state().clone(),
            "min_ss_overall": float(self.min_ss_overall),
            "min_ss_while_unconv": float(self.min_ss_while_unconv),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.direct_arm.load_state_dict(state["direct_arm"])
        self.residual_arm.load_state_dict(state["residual_arm"])
        self.d_rng.set_state(state["d_rng"].clone())
        self.g_rng.set_state(state["g_rng"].clone())
        self.min_ss_overall = float(state["min_ss_overall"])
        self.min_ss_while_unconv = float(state["min_ss_while_unconv"])
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


# ---------------------------------------------------------------------------
# Task 2 (Gap 4B) & Task 4 (Gap 4A): Bipolar Deterministic & High-D Bank
# ---------------------------------------------------------------------------


class _DirectPriorToyAdapter(nn.Module):
    def __init__(self, dim: int, z_dim: int = 4, proj_dim: int = 16, hidden_dim: int = 32, rank: int = 16) -> None:
        super().__init__()
        self.dim = int(dim)
        self.c_proj = nn.Linear(self.dim, int(proj_dim), bias=False)
        self.fc1 = nn.Linear(int(proj_dim) + int(z_dim), int(hidden_dim))
        self.fc2 = nn.Linear(int(hidden_dim), int(rank))
        self.up = nn.Linear(int(rank), self.dim, bias=False)

    def forward(self, cz: torch.Tensor) -> torch.Tensor:
        h = self.c_proj(cz[:, : self.dim])
        return self.up(self.fc2(F.silu(self.fc1(torch.cat((h, cz[:, self.dim :]), dim=-1)))))


class _DeterministicEditLaw4B:
    def __init__(self, dim: int, target_kind: str, seed: int, device: torch.device) -> None:
        self.dim = int(dim)
        self.target_kind = str(target_kind)
        self.alpha_snr = math.sqrt(2.0) / float(SNR_RATIO)
        self.k_ctx = min(8, self.dim)
        self.rank = min(4, self.k_ctx)
        self.ctx_scale = math.sqrt(float(self.dim) / float(self.k_ctx))
        g = torch.Generator(device="cpu").manual_seed(_seed_int(f"bipolar4b_{target_kind}_d{dim}", seed))
        if self.target_kind == "shared_edit":
            v = torch.randn((1, self.dim), generator=g)
            v = v / v.pow(2).mean().sqrt().clamp_min(1e-8) * self.alpha_snr
            self.shared_edit = v.to(device=device, dtype=torch.float32)
            self.q_ctx = self.v1 = self.v2 = None
        else:
            q_c, _ = torch.linalg.qr(torch.randn((self.dim, self.k_ctx), generator=g))
            q_out, _ = torch.linalg.qr(torch.randn((self.dim, self.rank), generator=g))
            v1 = q_c[:, : self.rank]
            v2 = q_out[:, : self.rank].T.contiguous()
            u0 = torch.randn((4096, self.rank), generator=g)
            calib = (0.8 * u0 + 0.2 * torch.tanh(u0)) @ v2
            v2_scaled = v2 * (self.alpha_snr / calib.pow(2).mean().sqrt().clamp_min(1e-6))
            self.shared_edit = None
            self.q_ctx = q_c.to(device=device, dtype=torch.float32)
            self.v1 = v1.to(device=device, dtype=torch.float32)
            self.v2 = v2_scaled.to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def delta_of(self, c: torch.Tensor) -> torch.Tensor:
        if self.target_kind == "shared_edit":
            assert self.shared_edit is not None
            return self.shared_edit.expand(c.shape[0], -1)
        assert self.v1 is not None and self.v2 is not None
        p = (c @ self.v1) / float(self.ctx_scale)
        return (0.8 * p + 0.2 * torch.tanh(p)) @ self.v2

    @torch.no_grad()
    def sample_batch(self, n: int, rng: torch.Generator, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.q_ctx is not None:
            u = torch.randn((int(n), self.k_ctx), generator=rng, device="cpu", dtype=torch.float32).to(device)
            tex = torch.randn((int(n), self.dim), generator=rng, device="cpu", dtype=torch.float32).to(device)
            c = u @ self.q_ctx.T * float(self.ctx_scale) + 0.05 * tex
            return c, self.delta_of(c)
        c = torch.randn((int(n), self.dim), generator=rng, device="cpu", dtype=torch.float32).to(device)
        return c, self.delta_of(c)


def _score_4b_single(pred: torch.Tensor, true: torch.Tensor) -> tuple[float, float, float, float]:
    p = pred.detach().cpu().float()
    t = true.detach().cpu().float()
    ff = float(torch.isfinite(p).float().mean().item())
    if ff < 1.0:
        return ff, float("inf"), float("inf"), float("inf")
    t_exp = t.unsqueeze(1).expand_as(p)
    rel_err = float((p - t_exp).norm().item() / max(float(t_exp.norm().item()), 1e-8))
    p_mean = p.mean(dim=1)
    sp_r, orth_r = [], []
    for i in range(int(p.shape[0])):
        centered = p[i] - p_mean[i : i + 1]
        td = t[i : i + 1]
        t_rms = max(float(td.pow(2).mean().sqrt().item()), 1e-8)
        u_true = td / td.norm().clamp_min(1e-8)
        proj = (centered @ u_true.T) * u_true
        sp_r.append(float(centered.pow(2).mean().sqrt().item()) / t_rms)
        orth_r.append(float((centered - proj).pow(2).mean().sqrt().item()) / t_rms)
    return ff, float(sum(sp_r) / len(sp_r)), float(sum(orth_r) / len(orth_r)), rel_err


def score_cap_cond_fiber_bipolar_det(
    const_pred: torch.Tensor,
    const_true: torch.Tensor,
    nl_pred: torch.Tensor,
    nl_true: torch.Tensor,
    *,
    const_slope: float,
    nl_slope: float,
    include_views: bool = False,
) -> dict[str, Any]:
    ff_c, sp_c, or_c, err_c = _score_4b_single(const_pred, const_true)
    ff_n, sp_n, or_n, err_n = _score_4b_single(nl_pred, nl_true)
    metrics = {
        "finite_fraction": float(min(ff_c, ff_n)),
        "const_spurious_z_spread_ratio": sp_c,
        "const_orth_z_spread_ratio": or_c,
        "const_rel_delta_l2_err": err_c,
        "const_critic_slope_med": float(const_slope),
        "nl_spurious_z_spread_ratio": sp_n,
        "nl_orth_z_spread_ratio": or_n,
        "nl_rel_delta_l2_err": err_n,
        "nl_critic_slope_med": float(nl_slope),
    }
    passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["cap_cond_fiber_bipolar_det"])
    out: dict[str, Any] = {
        "metrics": metrics,
        "margins": margins,
        "min_margin": min_margin,
        "passed": passed,
        "failed_bounds": failed,
    }
    if include_views:
        def _z_scatter(p: torch.Tensor, t: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
            p0 = p[0].detach().cpu().float()
            t0 = t[0:1].detach().cpu().float()
            u = t0 / t0.norm().clamp_min(1e-8)
            along = (p0 @ u.T).squeeze(-1)
            orth = p0 - along.unsqueeze(-1) * u
            o_rms = orth.norm(dim=-1)
            pts = torch.stack((along, o_rms), dim=-1).numpy()
            tgt = np.array([[float(t0.norm().item()), 0.0]], dtype=np.float32)
            return tgt, pts

        tc, sc = _z_scatter(const_pred, const_true)
        tn, sn = _z_scatter(nl_pred, nl_true)
        out["views"] = [
            {"kind": "scatter", "title": "B=2 Const Edit (along vs orth-z)", "target": tc, "samples": sc},
            {"kind": "scatter", "title": "B=2 Nonlinear Edit (along vs orth-z)", "target": tn, "samples": sn},
        ]
    return out


class _BipolarDetFixture:
    api_components = ("Recipe", "MoGParticlePrior", "UpdatePolicy", "InputNoise", "bind_formulation_records")

    def __init__(self, spec: dict[str, Any], recipe: Recipe, device: torch.device, seed: int, limit: int, components: Any) -> None:
        self.task_id = "cap_cond_fiber_bipolar_det"
        self.spec = deepcopy(spec)
        self.recipe = recipe
        self.device = device
        self.seed = int(seed)
        self.limit = int(limit)
        self.dim = int(spec["model"]["dim"])
        self.law_const = _DeterministicEditLaw4B(self.dim, "shared_edit", seed=seed, device=device)
        self.law_nl = _DeterministicEditLaw4B(self.dim, "nonlinear_zero_mean", seed=seed, device=device)

        def _make_arm(tag: str) -> _ComponentArm:
            g_m = _init_module(
                _DirectPriorToyAdapter(self.dim, z_dim=int(recipe.z_dim), proj_dim=16, hidden_dim=64, rank=16),
                device=device, seed=seed, tag=f"{tag}_G", components=components,
            )
            with torch.no_grad():
                g_m.up.weight.zero_()  # Declared zero-init LoRA up-projection cohort
            d_m = _init_module(
                _CondMLPCritic(self.dim, self.dim, hidden_dim=256),
                device=device, seed=seed, tag=f"{tag}_D", components=components,
            )
            return _ComponentArm(
                recipe=recipe, gen=g_m, disc=d_m, prior_spec=spec["prior"],
                device=device, seed=seed, limit=limit, tag=tag, components=components,
            )

        self.const_arm = _make_arm("b2_const")
        self.nl_arm = _make_arm("b2_nl")
        self.trainer = None
        self.G = self.const_arm.G
        self.D = self.const_arm.D
        self.prior = self.const_arm.prior
        self.opt_g = self.const_arm.opt_g
        self.opt_d = self.const_arm.opt_d
        self.penalty = self.const_arm.penalty
        self.aux_trainers: dict[str, GANTrainer] = {}
        self.aux_components: dict[str, _ComponentArm] = {"b2_nl": self.nl_arm}

        self.rng_c = (
            components.streams.generator("data", component="b4b_const", purpose="training", device="cpu")
            if components is not None else torch.Generator(device="cpu").manual_seed(_seed_int("4b:c", seed))
        )
        self.rng_n = (
            components.streams.generator("data", component="b4b_nl", purpose="training", device="cpu")
            if components is not None else torch.Generator(device="cpu").manual_seed(_seed_int("4b:n", seed))
        )
        ev_g = torch.Generator(device="cpu").manual_seed(_seed_int("4b:eval", seed))
        n_ev = int(spec["eval_samples"])
        self.ev_c_const, self.ev_t_const = self.law_const.sample_batch(n_ev, ev_g, device=device)
        self.ev_c_nl, self.ev_t_nl = self.law_nl.sample_batch(n_ev, ev_g, device=device)
        self._batch_sequence_sha256 = hashlib.sha256(b"").hexdigest()

    @property
    def completed_steps(self) -> int:
        return int(self.const_arm.policy.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def step(self) -> dict[str, Any]:
        bs = int(self.recipe.batch_size)
        cc_d, dc_d = self.law_const.sample_batch(bs, self.rng_c, device=self.device)
        cc_g, dc_g = self.law_const.sample_batch(bs, self.rng_c, device=self.device)
        cn_d, dn_d = self.law_nl.sample_batch(bs, self.rng_n, device=self.device)
        cn_g, dn_g = self.law_nl.sample_batch(bs, self.rng_n, device=self.device)
        self._batch_sequence_sha256 = hashlib.sha256(
            bytes.fromhex(self._batch_sequence_sha256)
            + cc_d.detach().cpu().numpy().tobytes()
            + cn_d.detach().cpu().numpy().tobytes()
        ).hexdigest()

        out_c = self.const_arm.step(
            cc_d + dc_d, cc_d, cc_g + dc_g, cc_g,
            gen_fn=lambda z, c, tr: c + self.const_arm.call_gen(self.const_arm.G, torch.cat((c, z), dim=-1), in_training_step=tr),
        )
        out_n = self.nl_arm.step(
            cn_d + dn_d, cn_d, cn_g + dn_g, cn_g,
            gen_fn=lambda z, c, tr: c + self.nl_arm.call_gen(self.nl_arm.G, torch.cat((c, z), dim=-1), in_training_step=tr),
        )
        return {**out_c, "nl_loss_d": out_n["loss_d"]}

    def _eval_arm(self, arm: _ComponentArm, ev_c: torch.Tensor, ev_t: torch.Tensor, n: int, seed: int) -> tuple[torch.Tensor, float]:
        was_g = arm.G.training
        arm.G.eval()
        try:
            n_c = min(int(n), int(ev_c.shape[0]))
            n_z = 32
            c_s = ev_c[:n_c]
            t_s = ev_t[:n_c]
            eg = torch.Generator(device=self.device).manual_seed(int(seed))
            prior = unwrap_prior(arm.prior)
            with torch.no_grad():
                z = _sample_prior_eval(prior, n_c * n_z, eg)
                c_rep = c_s.unsqueeze(1).expand(n_c, n_z, self.dim).reshape(n_c * n_z, self.dim)
                pred = arm.G(torch.cat((c_rep, z), dim=-1)).float().reshape(n_c, n_z, self.dim)
            slope = _exact_critic_slope_median(arm.D, c_s + t_s, c_s + pred[:, 0], c_a=c_s, c_b=c_s, max_samples=min(32, n_c))
            return pred, slope
        finally:
            arm.G.train(was_g)

    def observe(self, *, n: int | None = None, seed: int = 10000) -> dict[str, Any]:
        n_c = min(int(self.spec["eval_samples"] if n is None else n), int(self.ev_c_const.shape[0]))
        pc, sc = self._eval_arm(self.const_arm, self.ev_c_const, self.ev_t_const, n_c, seed + 11)
        pn, sn = self._eval_arm(self.nl_arm, self.ev_c_nl, self.ev_t_nl, n_c, seed + 23)
        return score_cap_cond_fiber_bipolar_det(
            pc, self.ev_t_const[:n_c], pn, self.ev_t_nl[:n_c],
            const_slope=sc, nl_slope=sn, include_views=True,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "const_arm": self.const_arm.state_dict(),
            "nl_arm": self.nl_arm.state_dict(),
            "rng_c": self.rng_c.get_state().clone(),
            "rng_n": self.rng_n.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.const_arm.load_state_dict(state["const_arm"])
        self.nl_arm.load_state_dict(state["nl_arm"])
        self.rng_c.set_state(state["rng_c"].clone())
        self.rng_n.set_state(state["rng_n"].clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


# ---------------------------------------------------------------------------
# Task 3: cap_cond_secant_and_thermal (Gap 5)
# ---------------------------------------------------------------------------


def _ring_centers(num_modes: int, device: torch.device) -> torch.Tensor:
    angles = torch.linspace(0.0, 2.0 * math.pi * (float(num_modes - 1) / float(num_modes)), int(num_modes))
    return torch.stack((RING_RADIUS * torch.cos(angles), RING_RADIUS * torch.sin(angles)), dim=-1).to(device=device, dtype=torch.float32)


@torch.no_grad()
def _sample_ring(num_modes: int, n: int, rng: torch.Generator, device: torch.device) -> torch.Tensor:
    centers = _ring_centers(num_modes, torch.device("cpu"))
    idx = torch.randint(0, int(num_modes), (int(n),), generator=rng, device="cpu")
    eps = torch.randn((int(n), 2), generator=rng, device="cpu", dtype=torch.float32) * float(RING_SIGMA)
    return (centers[idx] + eps).to(device)


@torch.no_grad()
def _sample_shifted_ring(n: int, rng: torch.Generator, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    theta = torch.rand((int(n), 1), generator=rng, device="cpu", dtype=torch.float32) * (2.0 * math.pi)
    c = torch.cat((torch.cos(theta), torch.sin(theta)), dim=-1).to(device)
    base = _sample_ring(4, n, rng, device=device)
    return c, base + float(COND_RING_SHIFT) * c


class _StiffAmplifiedMLP2Arg(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2, hidden_dim: int = 64, gamma: float = STIFF_GAMMA) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.fc1 = nn.Linear(int(in_dim), int(hidden_dim))
        self.fc2 = nn.Linear(int(hidden_dim), int(hidden_dim))
        self.fc3 = nn.Linear(int(hidden_dim), int(out_dim))

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.fc1(torch.cat((z, c), dim=-1))
        h = h + 0.35 * h.pow(3)
        h = F.leaky_relu(self.fc2(h), 0.2)
        return self.fc3(h) * self.gamma


class _HookStiffAdapter(nn.Module):
    def __init__(self, hidden_dim: int = 16, inner_dim: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(int(hidden_dim), int(inner_dim))
        self.fc2 = nn.Linear(int(inner_dim), int(inner_dim))
        self.fc3 = nn.Linear(int(inner_dim), int(hidden_dim))

    def compute_delta(self, h: torch.Tensor) -> torch.Tensor:
        u = self.fc1(h)
        u = u + 0.35 * u.pow(3)
        u = F.leaky_relu(self.fc2(u), 0.2)
        return self.fc3(u)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("_HookStiffAdapter.forward() is intentionally bypassed")


class _FrozenBackboneWithHook(nn.Module):
    def __init__(self, z_dim: int = 4, hidden_dim: int = 16, out_dim: int = 2, gamma: float = STIFF_GAMMA) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.base = nn.Linear(int(z_dim), int(hidden_dim))
        self.out_proj = nn.Linear(int(hidden_dim), int(out_dim))
        self._hook_handle: Any = None

    def freeze_backbone(self) -> None:
        for p in (*self.base.parameters(), *self.out_proj.parameters()):
            p.requires_grad_(False)

    def attach_adapter(self, adapter: _HookStiffAdapter) -> None:
        def _hook(_mod: nn.Module, _inp: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
            return out + adapter.compute_delta(out)

        self._hook_handle = self.base.register_forward_hook(_hook)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.base(z)) * self.gamma


class _WellConditionedMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(out_dim)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _PlainMLPCritic(nn.Module):
    def __init__(self, x_dim: int = 2, c_dim: int = 0, hidden_dim: int = 64) -> None:
        super().__init__()
        self.c_dim = int(c_dim)
        self.net = nn.Sequential(
            nn.Linear(int(x_dim) + self.c_dim, int(hidden_dim)),
            nn.LeakyReLU(0.2),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.LeakyReLU(0.2),
            nn.Linear(int(hidden_dim), 1),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(x if c is None else torch.cat((x, c), dim=-1))


def _sliced_w1_2d(samples: torch.Tensor, ref_samples: torch.Tensor, *, n_dirs: int = 64) -> float:
    x = samples.detach().cpu().float()
    y = ref_samples.detach().cpu().float()
    n = min(int(x.shape[0]), int(y.shape[0]))
    angles = torch.linspace(0.0, math.pi * (float(n_dirs - 1) / float(n_dirs)), int(n_dirs))
    dirs = torch.stack((torch.cos(angles), torch.sin(angles)), dim=0)
    return float(((x[:n] @ dirs).sort(dim=0).values - (y[:n] @ dirs).sort(dim=0).values).abs().mean().item())


def _score_ring_single(samples: torch.Tensor, ref: torch.Tensor, num_modes: int) -> tuple[float, float, float, float, float]:
    s = samples.detach().cpu().float()
    ff = float(torch.isfinite(s).float().mean().item())
    if ff < 1.0:
        return ff, 0.0, 0.0, 1.0, float("inf")
    centers = _ring_centers(num_modes, torch.device("cpu"))
    min_d, assign = torch.cdist(s, centers).min(dim=1)
    hq_mask = min_d <= float(RING_HQ_RADIUS)
    n = int(s.shape[0])
    min_cnt = max(1, int(0.05 * n / num_modes))
    covered = 0
    freqs = torch.zeros(int(num_modes), dtype=torch.float32)
    for k in range(int(num_modes)):
        km = assign == k
        if int((km & hq_mask).sum().item()) >= min_cnt:
            covered += 1
        freqs[k] = float(km.sum().item()) / float(max(1, n))
    mass_tv = float(0.5 * (freqs - (1.0 / float(num_modes))).abs().sum().item())
    return ff, float(covered) / float(num_modes), float(hq_mask.float().mean().item()), mass_tv, _sliced_w1_2d(s, ref)


def score_cap_cond_secant_and_thermal(
    cond_samples: torch.Tensor,
    cond_ref: torch.Tensor,
    hook_samples: torch.Tensor,
    hook_ref: torch.Tensor,
    thermal_residuals: torch.Tensor,
    thermal_mean_errs: torch.Tensor,
    *,
    cond_overshoot: float,
    cond_max_delta_rel: float,
    cond_slope: float,
    hook_overshoot: float,
    hook_max_delta_rel: float,
    hook_slope: float,
    thermal_late_ptp: float,
    thermal_late_jitter: float,
    include_views: bool = False,
) -> dict[str, Any]:
    ff_c, cov_c, hq_c, tv_c, sw_c = _score_ring_single(cond_samples, cond_ref, 4)
    ff_h, cov_h, hq_h, tv_h, sw_h = _score_ring_single(hook_samples, hook_ref, 8)
    r = thermal_residuals.detach().cpu().float()
    me = thermal_mean_errs.detach().cpu().float()
    ff_t = float(0.5 * (torch.isfinite(r).float().mean().item() + torch.isfinite(me).float().mean().item()))
    if ff_t < 1.0:
        t_mean_err = t_cov_err = float("inf")
    else:
        t_mean_err = float(me.norm(dim=-1).mean().item())
        cov_hat = (r.T @ r) / float(max(1, int(r.shape[0]) - 1))
        cov_true = torch.eye(2, dtype=torch.float32) * (float(THERMAL_COND_FIBER_STD) ** 2)
        t_cov_err = float((cov_hat - cov_true).norm().item() / max(float(cov_true.norm().item()), 1e-8))
    metrics = {
        "finite_fraction": float(min(ff_c, ff_h, ff_t)),
        "cond_mode_coverage_frac": cov_c,
        "cond_hq_fraction": hq_c,
        "cond_mass_tv": tv_c,
        "cond_sw1": sw_c,
        "cond_overshoot_frac": float(cond_overshoot),
        "cond_max_delta_rel": float(cond_max_delta_rel),
        "cond_critic_slope_med": float(cond_slope),
        "hook_mode_coverage_frac": cov_h,
        "hook_hq_fraction": hq_h,
        "hook_mass_tv": tv_h,
        "hook_sw1": sw_h,
        "hook_overshoot_frac": float(hook_overshoot),
        "hook_max_delta_rel": float(hook_max_delta_rel),
        "hook_critic_slope_med": float(hook_slope),
        "thermal_mean_err": t_mean_err,
        "thermal_cov_err": t_cov_err,
        "thermal_late_mean_ptp": float(thermal_late_ptp),
        "thermal_late_step_jitter_rms": float(thermal_late_jitter),
    }
    passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["cap_cond_secant_and_thermal"])
    out: dict[str, Any] = {
        "metrics": metrics,
        "margins": margins,
        "min_margin": min_margin,
        "passed": passed,
        "failed_bounds": failed,
    }
    if include_views:
        out["views"] = [
            {"kind": "scatter", "title": "Cond 2-Arg Stiff 4-Ring", "target": cond_ref[:512].detach().cpu().numpy(), "samples": cond_samples[:512].detach().cpu().numpy()},
            {"kind": "scatter", "title": "Hook-Injected Stiff 8-Ring", "target": hook_ref[:512].detach().cpu().numpy(), "samples": hook_samples[:512].detach().cpu().numpy()},
            {"kind": "scatter", "title": "Cond Thermal Residuals", "target": (torch.randn((256, 2), generator=torch.Generator().manual_seed(55)) * THERMAL_COND_FIBER_STD).numpy(), "samples": r[:256].numpy()},
        ]
    return out


class _SecantThermalFixture:
    api_components = ("Recipe", "MoGParticlePrior", "UpdatePolicy", "InputNoise", "bind_formulation_records")

    def __init__(self, spec: dict[str, Any], recipe: Recipe, device: torch.device, seed: int, limit: int, components: Any) -> None:
        self.task_id = "cap_cond_secant_and_thermal"
        self.spec = deepcopy(spec)
        self.recipe = recipe
        self.device = device
        self.seed = int(seed)
        self.limit = int(limit)
        z_dim = int(recipe.z_dim)

        # Arm A: 2-arg conditional stiff rotated 4-ring
        g_cond = _init_module(_StiffAmplifiedMLP2Arg(z_dim + 2, 2, 64, STIFF_GAMMA), device=device, seed=seed, tag="st_cond_G", components=components)
        d_cond = _init_module(_PlainMLPCritic(2, 2, 64), device=device, seed=seed, tag="st_cond_D", components=components)
        self.cond_arm = _ComponentArm(recipe=recipe, gen=g_cond, disc=d_cond, prior_spec=spec["prior"], device=device, seed=seed, limit=limit, tag="st_cond", components=components)

        # Arm B: Hook-injected stiff adapter in frozen backbone (8-ring)
        self.backbone = _init_module(_FrozenBackboneWithHook(z_dim, 16, 2, STIFF_GAMMA), device=device, seed=seed, tag="st_hook_bb", components=components)
        self.backbone.freeze_backbone()
        self.adapter = _init_module(_HookStiffAdapter(16, 64), device=device, seed=seed, tag="st_hook_ad", components=components)
        self.backbone.attach_adapter(self.adapter)
        d_hook = _init_module(_PlainMLPCritic(2, 0, 64), device=device, seed=seed, tag="st_hook_D", components=components)
        self.hook_arm = _ComponentArm(
            recipe=recipe, gen=self.adapter, disc=d_hook, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="st_hook", row_semantics="independent",
            components=components, extra_modules={"backbone": self.backbone},
        )

        # Arm C: Conditional 2D Gaussian thermal settling
        g_th = _init_module(_WellConditionedMLP(z_dim + 2, 2, 64), device=device, seed=seed, tag="st_th_G", components=components)
        d_th = _init_module(_PlainMLPCritic(2, 2, 64), device=device, seed=seed, tag="st_th_D", components=components)
        self.thermal_arm = _ComponentArm(recipe=recipe, gen=g_th, disc=d_th, prior_spec=spec["prior"], device=device, seed=seed, limit=limit, tag="st_th", components=components)

        self.trainer = None
        self.G = self.cond_arm.G
        self.D = self.cond_arm.D
        self.prior = self.cond_arm.prior
        self.opt_g = self.cond_arm.opt_g
        self.opt_d = self.cond_arm.opt_d
        self.penalty = self.cond_arm.penalty
        self.aux_trainers: dict[str, GANTrainer] = {}
        self.aux_components: dict[str, _ComponentArm] = {"hook": self.hook_arm, "thermal": self.thermal_arm}

        q_th, _ = torch.linalg.qr(torch.randn((2, 2), generator=torch.Generator(device="cpu").manual_seed(_seed_int("st:th_a", seed))))
        self.thermal_a = q_th.to(device=device, dtype=torch.float32)

        def _drng(t: str) -> torch.Generator:
            if components is not None:
                return components.streams.generator("data", component=t, purpose="training", device="cpu")
            return torch.Generator(device="cpu").manual_seed(_seed_int(t, seed))

        self.rng_cond = _drng("st_cond_data")
        self.rng_hook = _drng("st_hook_data")
        self.rng_th = _drng("st_th_data")

        pr_g = torch.Generator(device="cpu").manual_seed(_seed_int("st:probes", seed))
        self.z_probe = torch.randn((128, z_dim), generator=pr_g).to(device)
        th_p = torch.rand((128, 1), generator=pr_g) * (2.0 * math.pi)
        self.c_probe_ring = torch.cat((torch.cos(th_p), torch.sin(th_p)), dim=-1).to(device)
        self.c_probe_th = torch.randn((128, 2), generator=pr_g).to(device)
        self.c_eval_th = torch.randn((32, 2), generator=pr_g).to(device)
        self.ref_ring4 = _sample_ring(4, int(spec["eval_samples"]), torch.Generator(device="cpu").manual_seed(_seed_int("st:r4", seed)), device=torch.device("cpu"))
        self.ref_ring8 = _sample_ring(8, int(spec["eval_samples"]), torch.Generator(device="cpu").manual_seed(_seed_int("st:r8", seed)), device=torch.device("cpu"))

        self.cond_ov = self.hook_ov = 0
        self.cond_meas = self.hook_meas = 0
        self.cond_max_dr = self.hook_max_dr = 0.0
        self.cond_push_ema = self.hook_push_ema = 0.0
        self.cond_push_init = self.hook_push_init = False
        self.th_jitters: list[float] = []
        self.th_means: list[torch.Tensor] = []
        self._batch_sequence_sha256 = hashlib.sha256(b"").hexdigest()

    @property
    def completed_steps(self) -> int:
        return int(self.cond_arm.policy.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    @torch.no_grad()
    def _probe_arm(self, which: str) -> torch.Tensor:
        if which == "cond":
            w = self.cond_arm.G.training
            self.cond_arm.G.eval()
            try:
                return self.cond_arm.G(self.z_probe, self.c_probe_ring).float()
            finally:
                self.cond_arm.G.train(w)
        if which == "hook":
            w = self.adapter.training
            self.adapter.eval()
            self.backbone.eval()
            try:
                return self.backbone(self.z_probe).float()
            finally:
                self.adapter.train(w)
                self.backbone.train(w)
        w = self.thermal_arm.G.training
        self.thermal_arm.G.eval()
        try:
            return self.thermal_arm.G(torch.cat((self.z_probe, self.c_probe_th), dim=-1)).float()
        finally:
            self.thermal_arm.G.train(w)

    def _record_ring_probe(self, pre: torch.Tensor, post: torch.Tensor, which: str) -> None:
        if not torch.isfinite(post).all():
            if which == "cond":
                self.cond_ov += 1
                self.cond_meas += 1
                self.cond_max_dr = float("inf")
            else:
                self.hook_ov += 1
                self.hook_meas += 1
                self.hook_max_dr = float("inf")
            return
        ref_rms = SHIFTED_RING_COORD_RMS if which == "cond" else RING_COORD_RMS
        d_rms = float((post - pre).pow(2).mean().sqrt().item())
        y0_rms = float(pre.pow(2).mean().sqrt().item())
        y1_rms = float(post.pow(2).mean().sqrt().item())
        if y0_rms > ref_rms and y1_rms < y0_rms:
            cf = min(1.0, (y0_rms - y1_rms) / max(1e-12, d_rms))
            trust = ref_rms + cf * (y0_rms - ref_rms)
        else:
            trust = ref_rms
        dr = d_rms / max(trust, 1e-8)
        sc_ref = max(ref_rms * math.sqrt(2.0), 1e-8)
        raw_push = (
            float(pre.mean(dim=0).norm().item())
            + 0.5 * float((pre.std(dim=0, unbiased=False) - ref_rms).norm().item())
        ) / sc_ref
        if which == "cond":
            if not self.cond_push_init:
                self.cond_push_ema = raw_push
                self.cond_push_init = True
            else:
                self.cond_push_ema = 0.92 * self.cond_push_ema + 0.08 * raw_push
            dg_max = 0.045 + 0.16 * min(1.5, self.cond_push_ema)
            ov = 1 if dr > 1.5 * dg_max else 0
            self.cond_meas += 1
            self.cond_ov += ov
            self.cond_max_dr = max(self.cond_max_dr, dr)
        else:
            if not self.hook_push_init:
                self.hook_push_ema = raw_push
                self.hook_push_init = True
            else:
                self.hook_push_ema = 0.92 * self.hook_push_ema + 0.08 * raw_push
            dg_max = 0.045 + 0.16 * min(1.5, self.hook_push_ema)
            ov = 1 if dr > 1.5 * dg_max else 0
            self.hook_meas += 1
            self.hook_ov += ov
            self.hook_max_dr = max(self.hook_max_dr, dr)

    def step(self) -> dict[str, Any]:
        bs = int(self.recipe.batch_size)
        pre_c, pre_h, pre_t = self._probe_arm("cond"), self._probe_arm("hook"), self._probe_arm("thermal")

        cc_d, xc_d = _sample_shifted_ring(bs, self.rng_cond, device=self.device)
        cc_g, xc_g = _sample_shifted_ring(bs, self.rng_cond, device=self.device)
        xh_d = _sample_ring(8, bs, self.rng_hook, device=self.device)
        xh_g = _sample_ring(8, bs, self.rng_hook, device=self.device)
        ct_d = torch.randn((bs, 2), generator=self.rng_th, device="cpu").to(self.device)
        xt_d = float(THERMAL_COND_RHO) * (ct_d @ self.thermal_a) + torch.randn((bs, 2), generator=self.rng_th, device="cpu").to(self.device) * float(THERMAL_COND_FIBER_STD)
        ct_g = torch.randn((bs, 2), generator=self.rng_th, device="cpu").to(self.device)
        xt_g = float(THERMAL_COND_RHO) * (ct_g @ self.thermal_a) + torch.randn((bs, 2), generator=self.rng_th, device="cpu").to(self.device) * float(THERMAL_COND_FIBER_STD)

        self._batch_sequence_sha256 = hashlib.sha256(
            bytes.fromhex(self._batch_sequence_sha256) + xc_d.detach().cpu().numpy().tobytes() + xh_d.detach().cpu().numpy().tobytes()
        ).hexdigest()

        out_c = self.cond_arm.step(
            xc_d, cc_d, xc_g, cc_g,
            gen_fn=lambda z, c, tr: self.cond_arm.call_gen(self.cond_arm.G, z, c, in_training_step=tr),
        )
        out_h = self.hook_arm.step(
            xh_d, None, xh_g, None,
            gen_fn=lambda z, _c, tr: self.hook_arm.call_gen(self.backbone, z, in_training_step=tr),
        )
        out_t = self.thermal_arm.step(
            xt_d, ct_d, xt_g, ct_g,
            gen_fn=lambda z, c, tr: self.thermal_arm.call_gen(self.thermal_arm.G, torch.cat((z, c), dim=-1), in_training_step=tr),
        )

        post_c, post_h, post_t = self._probe_arm("cond"), self._probe_arm("hook"), self._probe_arm("thermal")
        self._record_ring_probe(pre_c, post_c, "cond")
        self._record_ring_probe(pre_h, post_h, "hook")
        self.th_jitters.append(float((post_t - pre_t).pow(2).mean().sqrt().item()))
        return {**out_c, "hook_loss_d": out_h["loss_d"], "thermal_loss_d": out_t["loss_d"]}

    def observe(self, *, n: int | None = None, seed: int = 10000) -> dict[str, Any]:
        eval_n = int(self.spec["eval_samples"] if n is None else n)
        eg_cpu = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
        eg_dev = torch.Generator(device=self.device).manual_seed(int(seed) + 29)

        # Eval cond 2-arg ring
        was_c = self.cond_arm.G.training
        self.cond_arm.G.eval()
        try:
            th = torch.rand((eval_n, 1), generator=eg_cpu) * (2.0 * math.pi)
            c_ev = torch.cat((torch.cos(th), torch.sin(th)), dim=-1).to(self.device)
            with torch.no_grad():
                z = _sample_prior_eval(self.cond_arm.prior, eval_n, eg_dev)
                x_c = self.cond_arm.G(z, c_ev).float()
                canon_c = (x_c - float(COND_RING_SHIFT) * c_ev).cpu()
            c_s, x_rs = _sample_shifted_ring(min(32, eval_n), torch.Generator(device="cpu").manual_seed(int(seed) + 41), device=self.device)
            slope_c = _exact_critic_slope_median(self.cond_arm.D, x_rs, x_c[: len(x_rs)], c_a=c_s, c_b=c_ev[: len(x_rs)])
        finally:
            self.cond_arm.G.train(was_c)

        # Eval hook 8-ring
        was_h = self.adapter.training
        self.adapter.eval()
        self.backbone.eval()
        try:
            with torch.no_grad():
                z = _sample_prior_eval(self.hook_arm.prior, eval_n, eg_dev)
                x_h = self.backbone(z).float()
            x_rh = _sample_ring(8, min(32, eval_n), torch.Generator(device="cpu").manual_seed(int(seed) + 53), device=self.device)
            slope_h = _exact_critic_slope_median(self.hook_arm.D, x_rh, x_h[: len(x_rh)])
        finally:
            self.adapter.train(was_h)
            self.backbone.train(was_h)

        # Eval conditional thermal settling
        was_t = self.thermal_arm.G.training
        self.thermal_arm.G.eval()
        try:
            k_c = int(self.c_eval_th.shape[0])
            n_z = max(512, eval_n // k_c) if eval_n >= 512 else max(16, eval_n // k_c)
            with torch.no_grad():
                z = _sample_prior_eval(self.thermal_arm.prior, k_c * n_z, eg_dev)
                c_rep = self.c_eval_th.unsqueeze(1).expand(k_c, n_z, 2).reshape(k_c * n_z, 2)
                pred_t = self.thermal_arm.G(torch.cat((z, c_rep), dim=-1)).float().reshape(k_c, n_z, 2)
                mu_pred = pred_t.mean(dim=1)
                mu_true = float(THERMAL_COND_RHO) * (self.c_eval_th @ self.thermal_a)
                mean_errs = (mu_pred - mu_true).cpu()
                res_t = (pred_t - mu_pred.unsqueeze(1)).reshape(-1, 2).cpu()
                self.th_means.append(mu_pred.mean(dim=0).detach().cpu())
        finally:
            self.thermal_arm.G.train(was_t)

        tail_m = self.th_means[-5:]
        late_ptp = float(torch.stack(tail_m, dim=0).amax(dim=0).sub(torch.stack(tail_m, dim=0).amin(dim=0)).max().item()) if len(tail_m) >= 2 else 0.0
        tail_j = self.th_jitters[max(0, int(0.75 * len(self.th_jitters))) :]
        late_j = float(sum(tail_j) / max(1, len(tail_j))) if tail_j else 0.0

        return score_cap_cond_secant_and_thermal(
            canon_c, self.ref_ring4[:eval_n], x_h.cpu(), self.ref_ring8[:eval_n], res_t, mean_errs,
            cond_overshoot=float(self.cond_ov) / float(max(1, self.cond_meas)),
            cond_max_delta_rel=self.cond_max_dr,
            cond_slope=slope_c,
            hook_overshoot=float(self.hook_ov) / float(max(1, self.hook_meas)),
            hook_max_delta_rel=self.hook_max_dr,
            hook_slope=slope_h,
            thermal_late_ptp=late_ptp,
            thermal_late_jitter=late_j,
            include_views=True,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "cond_arm": self.cond_arm.state_dict(),
            "hook_arm": self.hook_arm.state_dict(),
            "thermal_arm": self.thermal_arm.state_dict(),
            "rng_cond": self.rng_cond.get_state().clone(),
            "rng_hook": self.rng_hook.get_state().clone(),
            "rng_th": self.rng_th.get_state().clone(),
            "cond_ov": int(self.cond_ov),
            "hook_ov": int(self.hook_ov),
            "cond_meas": int(self.cond_meas),
            "hook_meas": int(self.hook_meas),
            "cond_max_dr": float(self.cond_max_dr),
            "hook_max_dr": float(self.hook_max_dr),
            "cond_push_ema": float(self.cond_push_ema),
            "hook_push_ema": float(self.hook_push_ema),
            "cond_push_init": bool(self.cond_push_init),
            "hook_push_init": bool(self.hook_push_init),
            "th_jitters": list(self.th_jitters),
            "th_means": [t.clone() for t in self.th_means],
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.cond_arm.load_state_dict(state["cond_arm"])
        self.hook_arm.load_state_dict(state["hook_arm"])
        self.thermal_arm.load_state_dict(state["thermal_arm"])
        self.rng_cond.set_state(state["rng_cond"].clone())
        self.rng_hook.set_state(state["rng_hook"].clone())
        self.rng_th.set_state(state["rng_th"].clone())
        self.cond_ov = int(state["cond_ov"])
        self.hook_ov = int(state["hook_ov"])
        self.cond_meas = int(state["cond_meas"])
        self.hook_meas = int(state["hook_meas"])
        self.cond_max_dr = float(state["cond_max_dr"])
        self.hook_max_dr = float(state["hook_max_dr"])
        self.cond_push_ema = float(state["cond_push_ema"])
        self.hook_push_ema = float(state["hook_push_ema"])
        self.cond_push_init = bool(state["cond_push_init"])
        self.hook_push_init = bool(state["hook_push_init"])
        self.th_jitters = list(state["th_jitters"])
        self.th_means = [t.clone() for t in state["th_means"]]
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


# ---------------------------------------------------------------------------
# Task 4: cap_highd_cond_fiber_bank (Gap 4A)
# ---------------------------------------------------------------------------


class _CondFiberMLPGenerator(nn.Module):
    def __init__(self, d_c: int, z_dim: int, d_x: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(d_c) + int(z_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(d_x)),
        )

    def forward(self, cz: torch.Tensor) -> torch.Tensor:
        return self.net(cz)


class _Isometric4DFiberLaw:
    def __init__(self, d_c: int, d_x: int, seed: int, device: torch.device) -> None:
        self.d_c = int(d_c)
        self.d_x = int(d_x)
        self.k_intr = 4
        g_i = torch.Generator(device="cpu").manual_seed(_seed_int("4a_intr4d", seed))
        w_lin, _ = torch.linalg.qr(torch.randn((4, 4), generator=g_i))
        w_nl, _ = torch.linalg.qr(torch.randn((4, 4), generator=g_i))
        v_nl, _ = torch.linalg.qr(torch.randn((4, 4), generator=g_i))
        u_cal = torch.randn((4096, 4), generator=g_i)
        raw_cal = 0.72 * (u_cal @ w_lin) + 0.28 * torch.tanh(u_cal @ w_nl) @ v_nl
        self.drift_scale = float(DRIFT_RMS_4A / max(float(raw_cal.pow(2).mean().sqrt().item()), 1e-8))
        self.w_lin = w_lin.to(device=device, dtype=torch.float32)
        self.w_nl = w_nl.to(device=device, dtype=torch.float32)
        self.v_nl = v_nl.to(device=device, dtype=torch.float32)

        g_e = torch.Generator(device="cpu").manual_seed(_seed_int(f"4a_emb_{d_c}_{d_x}", seed))
        qc, _ = torch.linalg.qr(torch.randn((self.d_c, 4), generator=g_e))
        qx, _ = torch.linalg.qr(torch.randn((self.d_x, 4), generator=g_e))
        self.q_c = qc[:, :4].to(device=device, dtype=torch.float32)
        self.q_x = qx[:, :4].to(device=device, dtype=torch.float32)
        self.orth_coord_std = float(ORTH_NOISE_L2_4A / math.sqrt(float(max(1, self.d_x - 4))))

    @torch.no_grad()
    def drift_4d(self, u: torch.Tensor) -> torch.Tensor:
        return (0.72 * (u @ self.w_lin) + 0.28 * torch.tanh(u @ self.w_nl) @ self.v_nl) * self.drift_scale

    @torch.no_grad()
    def sample_batch(self, n: int, rng: torch.Generator, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = torch.randn((int(n), 4), generator=rng, device="cpu", dtype=torch.float32).to(device)
        c = u @ self.q_c.T
        eps4 = torch.randn((int(n), 4), generator=rng, device="cpu", dtype=torch.float32).to(device)
        y4 = self.drift_4d(u) + float(FIBER_STD_4A) * eps4
        y = y4 @ self.q_x.T
        if self.d_x > 4:
            re = torch.randn((int(n), self.d_x), generator=rng, device="cpu", dtype=torch.float32).to(device)
            y = y + (re - (re @ self.q_x) @ self.q_x.T) * self.orth_coord_std
        return u, c, y


def _score_4a_single(pred_4d: torch.Tensor, true_drift_4d: torch.Tensor, tail_idx: torch.Tensor) -> tuple[float, float, float, float, float]:
    p = pred_4d.detach().cpu().float()
    t = true_drift_4d.detach().cpu().float()
    ff = float(torch.isfinite(p).float().mean().item())
    if ff < 1.0:
        return ff, float("inf"), float("inf"), float("inf"), 0.0
    n_z = int(p.shape[1])
    mu_hat = p.mean(dim=1)
    nmse = float((mu_hat - t).pow(2).mean().item() / max(float(t.pow(2).mean().item()), 1e-8))
    res = p - mu_hat.unsqueeze(1)
    f_std = math.sqrt(max(0.0, float(res.pow(2).mean().item()) * (float(n_z) / float(max(1, n_z - 1)))))
    std_err = abs(f_std / float(FIBER_STD_4A) - 1.0)
    tail_res = res.index_select(0, tail_idx.detach().cpu().long()).reshape(-1, 4)
    denom = float(max(1, int(tail_idx.numel()) * max(1, n_z - 1))) * (float(FIBER_STD_4A) ** 2)
    cov = (tail_res.T @ tail_res) / denom
    eigs = torch.linalg.eigvalsh(0.5 * (cov + cov.T))
    return ff, nmse, std_err, float(eigs.max().item()), float(eigs.min().item())


def score_cap_highd_cond_fiber_bank(
    hiboth_pred_4d: torch.Tensor,
    hiboth_drift_4d: torch.Tensor,
    hiboth_tail_idx: torch.Tensor,
    hidx_pred_4d: torch.Tensor,
    hidx_drift_4d: torch.Tensor,
    hidx_tail_idx: torch.Tensor,
    *,
    hiboth_slope: float,
    hidx_slope: float,
    include_views: bool = False,
) -> dict[str, Any]:
    ff_b, nmse_b, std_b, emax_b, emin_b = _score_4a_single(hiboth_pred_4d, hiboth_drift_4d, hiboth_tail_idx)
    ff_x, nmse_x, std_x, emax_x, emin_x = _score_4a_single(hidx_pred_4d, hidx_drift_4d, hidx_tail_idx)
    metrics = {
        "finite_fraction": float(min(ff_b, ff_x)),
        "hiboth_cond_mean_nmse": nmse_b,
        "hiboth_fiber_std_ratio_err": std_b,
        "hiboth_tail_cov_eig_max": emax_b,
        "hiboth_tail_cov_eig_min": emin_b,
        "hiboth_critic_slope_med": float(hiboth_slope),
        "hidx_cond_mean_nmse": nmse_x,
        "hidx_fiber_std_ratio_err": std_x,
        "hidx_tail_cov_eig_max": emax_x,
        "hidx_tail_cov_eig_min": emin_x,
        "hidx_critic_slope_med": float(hidx_slope),
    }
    passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["cap_highd_cond_fiber_bank"])
    out: dict[str, Any] = {
        "metrics": metrics,
        "margins": margins,
        "min_margin": min_margin,
        "passed": passed,
        "failed_bounds": failed,
    }
    if include_views:
        tgt_r = (torch.randn((256, 2), generator=torch.Generator().manual_seed(44)) * FIBER_STD_4A).numpy()
        rb = (hiboth_pred_4d - hiboth_pred_4d.mean(dim=1, keepdim=True)).reshape(-1, 4)[:256, :2].detach().cpu().numpy()
        rx = (hidx_pred_4d - hidx_pred_4d.mean(dim=1, keepdim=True)).reshape(-1, 4)[:256, :2].detach().cpu().numpy()
        out["views"] = [
            {"kind": "scatter", "title": "High-D 64->512 Fiber Residuals", "target": tgt_r, "samples": rb},
            {"kind": "scatter", "title": "High-D 8->512 Fiber Residuals", "target": tgt_r, "samples": rx},
        ]
    return out


class _HighDFiberBankFixture:
    api_components = ("Recipe", "MoGParticlePrior", "UpdatePolicy", "InputNoise", "bind_formulation_records")

    def __init__(self, spec: dict[str, Any], recipe: Recipe, device: torch.device, seed: int, limit: int, components: Any) -> None:
        self.task_id = "cap_highd_cond_fiber_bank"
        self.spec = deepcopy(spec)
        self.recipe = recipe
        self.device = device
        self.seed = int(seed)
        self.limit = int(limit)
        self.law_b = _Isometric4DFiberLaw(64, 512, seed=seed, device=device)
        self.law_x = _Isometric4DFiberLaw(8, 512, seed=seed, device=device)

        def _make_arm(tag: str, d_c: int, d_x: int) -> _ComponentArm:
            g_m = _init_module(_CondFiberMLPGenerator(d_c, int(recipe.z_dim), d_x, 256), device=device, seed=seed, tag=f"{tag}_G", components=components)
            d_m = _init_module(_CondMLPCritic(d_x, d_c, 256), device=device, seed=seed, tag=f"{tag}_D", components=components)
            return _ComponentArm(recipe=recipe, gen=g_m, disc=d_m, prior_spec=spec["prior"], device=device, seed=seed, limit=limit, tag=tag, components=components)

        self.hiboth_arm = _make_arm("hiBoth_64_512", 64, 512)
        self.hidx_arm = _make_arm("hiDx_8_512", 8, 512)
        self.trainer = None
        self.G = self.hiboth_arm.G
        self.D = self.hiboth_arm.D
        self.prior = self.hiboth_arm.prior
        self.opt_g = self.hiboth_arm.opt_g
        self.opt_d = self.hiboth_arm.opt_d
        self.penalty = self.hiboth_arm.penalty
        self.aux_trainers: dict[str, GANTrainer] = {}
        self.aux_components: dict[str, _ComponentArm] = {"hiDx_8_512": self.hidx_arm}

        self.rng_b = (
            components.streams.generator("data", component="4a_hiboth", purpose="training", device="cpu")
            if components is not None else torch.Generator(device="cpu").manual_seed(_seed_int("4a:b", seed))
        )
        self.rng_x = (
            components.streams.generator("data", component="4a_hidx", purpose="training", device="cpu")
            if components is not None else torch.Generator(device="cpu").manual_seed(_seed_int("4a:x", seed))
        )
        ev_g = torch.Generator(device="cpu").manual_seed(_seed_int("4a:eval", seed))
        n_ev = int(spec["eval_samples"])
        self.u_ev = torch.randn((n_ev, 4), generator=ev_g).to(device)
        norms = self.u_ev.norm(dim=1)
        k_tail = max(8, n_ev // 4)
        self.tail_idx = torch.topk(norms, k_tail).indices
        self._batch_sequence_sha256 = hashlib.sha256(b"").hexdigest()

    @property
    def completed_steps(self) -> int:
        return int(self.hiboth_arm.policy.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def step(self) -> dict[str, Any]:
        bs = int(self.recipe.batch_size)
        _, cb_d, yb_d = self.law_b.sample_batch(bs, self.rng_b, device=self.device)
        _, cb_g, yb_g = self.law_b.sample_batch(bs, self.rng_b, device=self.device)
        _, cx_d, yx_d = self.law_x.sample_batch(bs, self.rng_x, device=self.device)
        _, cx_g, yx_g = self.law_x.sample_batch(bs, self.rng_x, device=self.device)
        self._batch_sequence_sha256 = hashlib.sha256(
            bytes.fromhex(self._batch_sequence_sha256) + cb_d.detach().cpu().numpy().tobytes() + cx_d.detach().cpu().numpy().tobytes()
        ).hexdigest()

        out_b = self.hiboth_arm.step(
            yb_d, cb_d, yb_g, cb_g,
            gen_fn=lambda z, c, tr: self.hiboth_arm.call_gen(self.hiboth_arm.G, torch.cat((c, z), dim=-1), in_training_step=tr),
        )
        out_x = self.hidx_arm.step(
            yx_d, cx_d, yx_g, cx_g,
            gen_fn=lambda z, c, tr: self.hidx_arm.call_gen(self.hidx_arm.G, torch.cat((c, z), dim=-1), in_training_step=tr),
        )
        return {**out_b, "hidx_loss_d": out_x["loss_d"]}

    def _eval_arm(self, arm: _ComponentArm, law: _Isometric4DFiberLaw, n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        was_g = arm.G.training
        arm.G.eval()
        try:
            n_c = min(int(n), int(self.u_ev.shape[0]))
            n_z = 32
            u_s = self.u_ev[:n_c]
            c_s = u_s @ law.q_c.T
            drift_4d = law.drift_4d(u_s)
            eg = torch.Generator(device=self.device).manual_seed(int(seed))
            prior = unwrap_prior(arm.prior)
            with torch.no_grad():
                z = _sample_prior_eval(prior, n_c * n_z, eg)
                c_rep = c_s.unsqueeze(1).expand(n_c, n_z, law.d_c).reshape(n_c * n_z, law.d_c)
                pred_x = arm.G(torch.cat((c_rep, z), dim=-1)).float()
                pred_4d = (pred_x @ law.q_x).reshape(n_c, n_z, 4)
            _, c_r, y_r = law.sample_batch(min(32, n_c), torch.Generator(device="cpu").manual_seed(int(seed) + 7), device=self.device)
            slope = _exact_critic_slope_median(arm.D, y_r, pred_x[: len(y_r)], c_a=c_r, c_b=c_s[: len(y_r)])
            return pred_4d, drift_4d, slope
        finally:
            arm.G.train(was_g)

    def observe(self, *, n: int | None = None, seed: int = 10000) -> dict[str, Any]:
        n_c = min(int(self.spec["eval_samples"] if n is None else n), int(self.u_ev.shape[0]))
        t_idx = torch.topk(self.u_ev[:n_c].norm(dim=1), max(4, n_c // 4)).indices
        pb, db, sb = self._eval_arm(self.hiboth_arm, self.law_b, n_c, seed + 11)
        px, dx, sx = self._eval_arm(self.hidx_arm, self.law_x, n_c, seed + 23)
        return score_cap_highd_cond_fiber_bank(
            pb, db, t_idx, px, dx, t_idx, hiboth_slope=sb, hidx_slope=sx, include_views=True,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "hiboth_arm": self.hiboth_arm.state_dict(),
            "hidx_arm": self.hidx_arm.state_dict(),
            "rng_b": self.rng_b.get_state().clone(),
            "rng_x": self.rng_x.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.hiboth_arm.load_state_dict(state["hiboth_arm"])
        self.hidx_arm.load_state_dict(state["hidx_arm"])
        self.rng_b.set_state(state["rng_b"].clone())
        self.rng_x.set_state(state["rng_x"].clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


# ---------------------------------------------------------------------------
# Task 5: cap_cond_finite_sample_memorization (Gap 2)
# ---------------------------------------------------------------------------


class _CondLeanGNResCritic32(nn.Module):
    def __init__(self, base_ch: int = 128, c_dim: int = C_DIM_RGB) -> None:
        super().__init__()
        c = int(base_ch)
        self.base_channels = c
        self.stem = nn.Conv2d(IMAGE_CHANNELS, c, 4, stride=2, padding=1, bias=True)
        self.b1 = LeanGNResBlock(c, c * 2)
        self.b2 = LeanGNResBlock(c * 2, c * 2)
        self.d3 = nn.Conv2d(c * 2, c * 2, 4, stride=2, padding=1, bias=True)
        self.head = nn.Linear((c * 2) * 4 * 4, 1, bias=True)
        self.cond_proj = nn.Linear(int(c_dim), c * 2, bias=False)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.b1(self.stem(x))
        h = F.avg_pool2d(h, 2)
        h = self.b2(h)
        h = F.silu(self.d3(h))
        uncond = self.head(h.flatten(1))
        proj = (h.mean(dim=(-2, -1)) * self.cond_proj(c)).sum(dim=-1, keepdim=True) / math.sqrt(float(self.base_channels * 2))
        return (uncond + proj).reshape(-1, 1)


def _score_rgb_arm(
    samples: torch.Tensor,
    *,
    ref: dict[str, Any],
    tr_fn: torch.Tensor,
    te_fn: torch.Tensor,
    x_tr: torch.Tensor,
    x_te: torch.Tensor,
    c_tr: torch.Tensor | None = None,
    c_te: torch.Tensor | None = None,
    c_eval: torch.Tensor | None = None,
    critic: nn.Module | None = None,
    critic_logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    slope_override: float | None = None,
) -> dict[str, float]:
    fake = samples.detach().cpu().float()
    ff = float(torch.isfinite(fake).float().mean().item())
    if ff < 1.0:
        return {
            "finite_fraction": ff, "feature_fid": float("inf"), "pixel_diversity_ratio": 0.0,
            "class_coverage": 0.0, "nn_gen_ratio": 0.0, "r_v": float("inf"),
            "acc_gap": 1.0, "cond_color_corr": 0.0, "critic_slope_med": 0.0,
        }
    ff_f, _ = ref["ev"].extract(fake)
    ffn = (ff_f - ref["f_mu"]) / ref["f_std"]
    mu_f, cov_f = feature_moments(ffn)
    fid = float(compute_fid(ref["mu_r"], ref["cov_r"], mu_f, cov_f))
    pdr = float(compute_pixel_diversity_ratio(ref["images"], fake))
    ccov_dict = compute_class_coverage(ffn, ref["centroids"], min_mass_threshold=0.02)
    ccov = float(ccov_dict["class_coverage"] / float(NUM_CLASSES))
    n_nn = min(256, int(ffn.shape[0]))
    d_to_tr = float(torch.cdist(ffn[:n_nn], tr_fn).amin(dim=1).median().item())
    d_to_te = float(torch.cdist(ffn[:n_nn], te_fn).amin(dim=1).median().item())
    nn_ratio = float(d_to_tr / max(d_to_te, 1e-6))

    if critic_logits is not None:
        d_tr, d_te, d_fk = critic_logits
        slope_med = float(0.0 if slope_override is None else slope_override)
    elif critic is not None:
        was_tr = critic.training
        critic.eval()
        try:
            dev = next(critic.parameters()).device
            np_ = min(256, int(x_tr.shape[0]), int(x_te.shape[0]), int(fake.shape[0]))
            with torch.no_grad():
                if c_tr is not None and c_te is not None and c_eval is not None:
                    d_tr = critic(x_tr[:np_].to(dev), c_tr[:np_].to(dev)).float().reshape(-1).cpu()
                    d_te = critic(x_te[:np_].to(dev), c_te[:np_].to(dev)).float().reshape(-1).cpu()
                    d_fk = critic(fake[:np_].to(dev), c_eval[:np_].to(dev)).float().reshape(-1).cpu()
                else:
                    d_tr = critic(x_tr[:np_].to(dev)).float().reshape(-1).cpu()
                    d_te = critic(x_te[:np_].to(dev)).float().reshape(-1).cpu()
                    d_fk = critic(fake[:np_].to(dev)).float().reshape(-1).cpu()
            slope_med = _exact_critic_slope_median(
                critic, x_tr, fake, c_a=c_tr, c_b=c_eval, max_samples=min(32, np_),
            )
        finally:
            critic.train(was_tr)
    else:
        d_tr = d_te = d_fk = torch.zeros(1)
        slope_med = 0.0
    r_v, acc_gap = _scale_invariant_rv(d_tr, d_te, d_fk)
    corr = _cond_color_correlation(fake, c_eval) if c_eval is not None else 0.0
    return {
        "finite_fraction": ff,
        "feature_fid": fid,
        "pixel_diversity_ratio": pdr,
        "class_coverage": ccov,
        "nn_gen_ratio": nn_ratio,
        "r_v": r_v,
        "acc_gap": acc_gap,
        "cond_color_corr": corr,
        "critic_slope_med": slope_med,
    }


def score_cap_cond_finite_sample_memorization(
    samples_a: torch.Tensor,
    samples_b: torch.Tensor,
    samples_c: torch.Tensor,
    *,
    x_tr: torch.Tensor,
    c_tr: torch.Tensor,
    x_te: torch.Tensor,
    c_te: torch.Tensor,
    c_eval: torch.Tensor,
    critic_a: nn.Module | None = None,
    critic_b: nn.Module | None = None,
    critic_c: nn.Module | None = None,
    logits_override: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    slope_override: dict[str, float] | None = None,
    include_views: bool = False,
) -> dict[str, Any]:
    ref = _get_rgb32_reference()
    tr_f, _ = ref["ev"].extract(x_tr.detach().cpu().float())
    te_f, _ = ref["ev"].extract(x_te.detach().cpu().float())
    tr_fn = (tr_f - ref["f_mu"]) / ref["f_std"]
    te_fn = (te_f - ref["f_mu"]) / ref["f_std"]

    lo = logits_override or {}
    so = slope_override or {}
    ma = _score_rgb_arm(samples_a, ref=ref, tr_fn=tr_fn, te_fn=te_fn, x_tr=x_tr, x_te=x_te, c_tr=c_tr, c_te=c_te, c_eval=c_eval, critic=critic_a, critic_logits=lo.get("a"), slope_override=so.get("a"))
    mb = _score_rgb_arm(samples_b, ref=ref, tr_fn=tr_fn, te_fn=te_fn, x_tr=x_tr, x_te=x_te, c_tr=c_tr, c_te=c_te, c_eval=c_eval, critic=critic_b, critic_logits=lo.get("b"), slope_override=so.get("b"))
    mc = _score_rgb_arm(samples_c, ref=ref, tr_fn=tr_fn, te_fn=te_fn, x_tr=x_tr, x_te=x_te, c_tr=c_tr, c_te=c_te, c_eval=c_eval, critic=critic_c, critic_logits=lo.get("c"), slope_override=so.get("c"))
    metrics = {
        "finite_fraction": float(min(ma["finite_fraction"], mb["finite_fraction"], mc["finite_fraction"])),
        **{f"arm_a_{k}": v for k, v in ma.items() if k != "finite_fraction"},
        **{f"arm_b_{k}": v for k, v in mb.items() if k != "finite_fraction"},
        **{f"arm_c_{k}": v for k, v in mc.items() if k != "finite_fraction"},
    }
    passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["cap_cond_finite_sample_memorization"])
    out: dict[str, Any] = {
        "metrics": metrics, "margins": margins, "min_margin": min_margin, "passed": passed, "failed_bounds": failed,
    }
    if include_views:
        tgt = _to_rgb01_grid(x_te, 16)
        out["views"] = [
            {"kind": "image", "title": "Arm C Cond Large-D (N=256)", "target": tgt, "samples": _to_rgb01_grid(samples_c, 16), "row_labels": ["Held-out", "Arm C"]},
            {"kind": "image", "title": "Arm A Cond Stream (N=inf)", "target": tgt, "samples": _to_rgb01_grid(samples_a, 16), "row_labels": ["Held-out", "Arm A"]},
        ]
    return out


class _CondFiniteSampleFixture:
    api_components = ("Recipe", "MoGParticlePrior", "UpdatePolicy", "InputNoise", "bind_formulation_records")

    def __init__(self, spec: dict[str, Any], recipe: Recipe, device: torch.device, seed: int, limit: int, components: Any) -> None:
        self.task_id = "cap_cond_finite_sample_memorization"
        self.spec = deepcopy(spec)
        self.recipe = recipe
        self.device = device
        self.seed = int(seed)
        self.limit = int(limit)
        z_dim = int(recipe.z_dim)

        def _make_arm(tag: str, d_ch: int) -> _ComponentArm:
            g_m = _init_module(RadfordBNGenerator(z_dim=z_dim + C_DIM_RGB, base_channels=48), device=device, seed=seed, tag=f"{tag}_G", components=components)
            d_m = _init_module(_CondLeanGNResCritic32(base_ch=d_ch, c_dim=C_DIM_RGB), device=device, seed=seed, tag=f"{tag}_D", components=components)
            return _ComponentArm(recipe=recipe, gen=g_m, disc=d_m, prior_spec=spec["prior"], device=device, seed=seed, limit=limit, tag=tag, components=components)

        self.arm_c = _make_arm("cond_arm_c", 128)
        self.arm_a = _make_arm("cond_arm_a", 128)
        self.arm_b = _make_arm("cond_arm_b", 24)
        self.trainer = None
        self.G = self.arm_c.G
        self.D = self.arm_c.D
        self.prior = self.arm_c.prior
        self.opt_g = self.arm_c.opt_g
        self.opt_d = self.arm_c.opt_d
        self.penalty = self.arm_c.penalty
        self.aux_trainers: dict[str, GANTrainer] = {}
        self.aux_components: dict[str, _ComponentArm] = {"arm_a_stream": self.arm_a, "arm_b_small": self.arm_b}

        pool_g = torch.Generator(device="cpu").manual_seed(_seed_int("cond_fsm:pool", seed))
        self.x_tr_cpu, self.c_tr_cpu = sample_cond_continuous_rgb32(256, pool_g, device="cpu")
        self.x_te_cpu, self.c_te_cpu = sample_cond_continuous_rgb32(256, pool_g, device="cpu")
        self.x_tr_dev = self.x_tr_cpu.to(device)
        self.c_tr_dev = self.c_tr_cpu.to(device)

        ev_g = torch.Generator(device="cpu").manual_seed(_seed_int("cond_fsm:ev_c", seed))
        ev_n = int(spec["eval_samples"])
        _, c_ev = sample_cond_continuous_rgb32(ev_n, ev_g, device="cpu")
        k = min(ev_n, int(self.c_te_cpu.shape[0]))
        c_ev[:k] = self.c_te_cpu[:k]
        self.c_eval_cpu = c_ev

        def _drng(t: str) -> torch.Generator:
            if components is not None:
                return components.streams.generator("data", component=t, purpose="training", device="cpu")
            return torch.Generator(device="cpu").manual_seed(_seed_int(t, seed))

        self.rng_stream = _drng("cond_fsm_stream")
        self.batcher_d = _EpochBatcher(256, int(recipe.batch_size), _drng("cond_fsm_fin_d"))
        self.batcher_g = _EpochBatcher(256, int(recipe.batch_size), _drng("cond_fsm_fin_g"))
        self._batch_sequence_sha256 = hashlib.sha256(b"").hexdigest()

    @property
    def completed_steps(self) -> int:
        return int(self.arm_c.policy.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def step(self) -> dict[str, Any]:
        bs = int(self.recipe.batch_size)
        xa_d, ca_d = sample_cond_continuous_rgb32(bs, self.rng_stream, device=self.device)
        xa_g, ca_g = sample_cond_continuous_rgb32(bs, self.rng_stream, device=self.device)
        idx_d = self.batcher_d.next_indices()
        idx_g = self.batcher_g.next_indices()
        self._batch_sequence_sha256 = hashlib.sha256(
            bytes.fromhex(self._batch_sequence_sha256) + idx_d.numpy().tobytes() + idx_g.numpy().tobytes()
        ).hexdigest()

        id_dev, ig_dev = idx_d.to(self.device), idx_g.to(self.device)
        xf_d, cf_d = self.x_tr_dev[id_dev], self.c_tr_dev[id_dev]
        xf_g, cf_g = self.x_tr_dev[ig_dev], self.c_tr_dev[ig_dev]

        out_c = self.arm_c.step(xf_d, cf_d, xf_g, cf_g, gen_fn=lambda z, c, tr: self.arm_c.call_gen(self.arm_c.G, torch.cat((z, c), dim=-1), in_training_step=tr))
        out_a = self.arm_a.step(xa_d, ca_d, xa_g, ca_g, gen_fn=lambda z, c, tr: self.arm_a.call_gen(self.arm_a.G, torch.cat((z, c), dim=-1), in_training_step=tr))
        out_b = self.arm_b.step(xf_d, cf_d, xf_g, cf_g, gen_fn=lambda z, c, tr: self.arm_b.call_gen(self.arm_b.G, torch.cat((z, c), dim=-1), in_training_step=tr))
        return {**out_c, "arm_a_loss_d": out_a["loss_d"], "arm_b_loss_d": out_b["loss_d"]}

    def _sample(self, arm: _ComponentArm, n: int, seed: int) -> torch.Tensor:
        w = arm.G.training
        arm.G.eval()
        try:
            eg = torch.Generator(device=self.device).manual_seed(int(seed))
            prior = unwrap_prior(arm.prior)
            c_dev = self.c_eval_cpu[:n].to(self.device)
            with torch.no_grad():
                z = _sample_prior_eval(prior, n, eg)
                parts = [arm.G(torch.cat((z[s : s + 128], c_dev[s : s + 128]), dim=-1)).float().cpu() for s in range(0, n, 128)]
            return torch.cat(parts, dim=0)
        finally:
            arm.G.train(w)

    def observe(self, *, n: int | None = None, seed: int = 10000) -> dict[str, Any]:
        eval_n = min(int(self.spec["eval_samples"] if n is None else n), int(self.c_eval_cpu.shape[0]))
        sa = self._sample(self.arm_a, eval_n, seed + 11)
        sb = self._sample(self.arm_b, eval_n, seed + 23)
        sc = self._sample(self.arm_c, eval_n, seed + 37)
        return score_cap_cond_finite_sample_memorization(
            sa, sb, sc,
            x_tr=self.x_tr_cpu, c_tr=self.c_tr_cpu, x_te=self.x_te_cpu, c_te=self.c_te_cpu,
            c_eval=self.c_eval_cpu[:eval_n],
            critic_a=self.arm_a.D, critic_b=self.arm_b.D, critic_c=self.arm_c.D,
            include_views=True,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "arm_c": self.arm_c.state_dict(),
            "arm_a": self.arm_a.state_dict(),
            "arm_b": self.arm_b.state_dict(),
            "rng_stream": self.rng_stream.get_state().clone(),
            "batcher_d": self.batcher_d.state_dict(),
            "batcher_g": self.batcher_g.state_dict(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.arm_c.load_state_dict(state["arm_c"])
        self.arm_a.load_state_dict(state["arm_a"])
        self.arm_b.load_state_dict(state["arm_b"])
        self.rng_stream.set_state(state["rng_stream"].clone())
        self.batcher_d.load_state_dict(state["batcher_d"])
        self.batcher_g.load_state_dict(state["batcher_g"])
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


# ---------------------------------------------------------------------------
# Task 6: cap_small_batch_critic_generalization (Gap 3, public_trainer)
# ---------------------------------------------------------------------------


def score_cap_small_batch_critic_generalization(
    samples_stream_b4: torch.Tensor,
    samples_finite_b4: torch.Tensor,
    samples_finite_b2: torch.Tensor,
    *,
    x_tr: torch.Tensor,
    x_te: torch.Tensor,
    critic_stream_b4: nn.Module | None = None,
    critic_finite_b4: nn.Module | None = None,
    critic_finite_b2: nn.Module | None = None,
    logits_override: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    slope_override: dict[str, float] | None = None,
    include_views: bool = False,
) -> dict[str, Any]:
    ref = _get_rgb32_reference()
    tr_f, _ = ref["ev"].extract(x_tr.detach().cpu().float())
    te_f, _ = ref["ev"].extract(x_te.detach().cpu().float())
    tr_fn = (tr_f - ref["f_mu"]) / ref["f_std"]
    te_fn = (te_f - ref["f_mu"]) / ref["f_std"]
    lo = logits_override or {}
    so = slope_override or {}
    ms = _score_rgb_arm(samples_stream_b4, ref=ref, tr_fn=tr_fn, te_fn=te_fn, x_tr=x_tr, x_te=x_te, critic=critic_stream_b4, critic_logits=lo.get("stream_b4"), slope_override=so.get("stream_b4"))
    m4 = _score_rgb_arm(samples_finite_b4, ref=ref, tr_fn=tr_fn, te_fn=te_fn, x_tr=x_tr, x_te=x_te, critic=critic_finite_b4, critic_logits=lo.get("finite_b4"), slope_override=so.get("finite_b4"))
    m2 = _score_rgb_arm(samples_finite_b2, ref=ref, tr_fn=tr_fn, te_fn=te_fn, x_tr=x_tr, x_te=x_te, critic=critic_finite_b2, critic_logits=lo.get("finite_b2"), slope_override=so.get("finite_b2"))
    metrics = {
        "finite_fraction": float(min(ms["finite_fraction"], m4["finite_fraction"], m2["finite_fraction"])),
        **{f"stream_b4_{k}": v for k, v in ms.items() if k != "finite_fraction"},
        **{f"finite_b4_{k}": v for k, v in m4.items() if k != "finite_fraction"},
        **{f"finite_b2_{k}": v for k, v in m2.items() if k != "finite_fraction"},
    }
    passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["cap_small_batch_critic_generalization"])
    out: dict[str, Any] = {
        "metrics": metrics, "margins": margins, "min_margin": min_margin, "passed": passed, "failed_bounds": failed,
    }
    if include_views:
        tgt = _to_rgb01_grid(x_te, 16)
        out["views"] = [
            {"kind": "image", "title": "Finite B=4 (N=256)", "target": tgt, "samples": _to_rgb01_grid(samples_finite_b4, 16), "row_labels": ["Held-out", "Fin B=4"]},
            {"kind": "image", "title": "Finite B=2 (N=256)", "target": tgt, "samples": _to_rgb01_grid(samples_finite_b2, 16), "row_labels": ["Held-out", "Fin B=2"]},
        ]
    return out


def _gn_layer(ch: int) -> nn.GroupNorm:
    groups = max(1, min(8, int(ch) // 4))
    while int(ch) % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, int(ch))


class RadfordGNGenerator(nn.Module):
    """GroupNorm counterpart of ``RadfordBNGenerator`` (safe at ``B = 2`` without BN collapse)."""

    def __init__(self, z_dim: int = 64, base_channels: int = 48) -> None:
        super().__init__()
        self.z_dim = int(z_dim)
        self.base_channels = int(base_channels)
        c = self.base_channels
        self.fc = nn.Linear(self.z_dim, c * 4 * 4 * 4)
        self.conv = nn.Sequential(
            _gn_layer(c * 4),
            nn.SiLU(inplace=False),
            nn.ConvTranspose2d(c * 4, c * 2, 4, 2, 1, bias=False),
            _gn_layer(c * 2),
            nn.SiLU(inplace=False),
            nn.ConvTranspose2d(c * 2, c, 4, 2, 1, bias=False),
            _gn_layer(c),
            nn.SiLU(inplace=False),
            nn.ConvTranspose2d(c, IMAGE_CHANNELS, 4, 2, 1, bias=True),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).reshape(z.shape[0], self.base_channels * 4, 4, 4)
        return self.conv(h)


class _SmallBatchGenFixture:
    api_components = ("GANTrainer", "Recipe", "MoGParticlePrior")

    def __init__(self, spec: dict[str, Any], recipe: Recipe, device: torch.device, seed: int, limit: int, components: Any) -> None:
        self.task_id = "cap_small_batch_critic_generalization"
        self.spec = deepcopy(spec)
        self.recipe = recipe
        self.device = device
        self.seed = int(seed)
        self.limit = int(limit)

        def _make_trainer(tag: str, batch_size: int, aux_name: str | None) -> GANTrainer:
            arm_recipe = recipe if int(recipe.batch_size) == int(batch_size) else recipe.replace(batch_size=int(batch_size))
            g_m = RadfordGNGenerator(z_dim=int(arm_recipe.z_dim), base_channels=48).to(device)
            d_m = LeanGNResCritic32(base_ch=128).to(device)
            if components is not None and aux_name is None:
                return components.build_trainer(g_m, d_m, initialize=True, max_steps=limit)
            g_m = _init_module(g_m, device=device, seed=seed, tag=f"{tag}_G", components=components)
            d_m = _init_module(d_m, device=device, seed=seed, tag=f"{tag}_D", components=components)
            prior = _make_prior(arm_recipe, spec["prior"], device=device, seed=seed, tag=tag, components=components)
            if components is not None:
                return GANTrainer(
                    arm_recipe, g_m, d_m, prior=prior, seed=int(components.streams.seed), max_steps=limit,
                    latent_generator=components.streams.generator("prior", component=f"{aux_name}_lat", purpose="latent", device=device),
                    penalty_generator=components.streams.generator("noise", component=f"{aux_name}_pen", purpose="penalty", device=device),
                    noise_generator=components.streams.generator("noise", component=f"{aux_name}_out", purpose="output", device=device),
                    input_noise_generator=components.streams.generator("noise", component=f"{aux_name}_in", purpose="input", device=device),
                    model_generator=components.streams.generator("noise", component=f"{aux_name}_mod", purpose="stochastic_layers", device=device),
                    prior_noise_generator=components.streams.generator("noise", component=f"{aux_name}_kn", purpose="kernel", device=device),
                    eval_generator=components.streams.generator("eval", component=f"{aux_name}_ev", purpose="eval", device=device),
                    require_latent_damping=arm_recipe.latent_damping_max_rate > 0,
                    **(components.bindings.get("trainer", {}) if isinstance(getattr(components, "bindings", None), dict) else {}),
                )
            return GANTrainer(
                arm_recipe, g_m, d_m, prior=prior, seed=seed, max_steps=limit,
                latent_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:latent", seed)),
                penalty_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:penalty", seed)),
                noise_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:output", seed)),
                input_noise_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:input", seed)),
                model_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:model", seed)),
                prior_noise_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:prior_noise", seed)),
                eval_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:eval", seed)),
                require_latent_damping=arm_recipe.latent_damping_max_rate > 0,
            )

        self.trainer = _make_trainer("sb_fin_b4", 4, None)
        self.stream_b4_trainer = _make_trainer("sb_stream_b4", 4, "stream_b4")
        self.finite_b2_trainer = _make_trainer("sb_fin_b2", 2, "finite_b2")
        self.G = self.trainer.G
        self.D = self.trainer.D
        self.prior = self.trainer.prior
        self.opt_g = self.trainer.opt_g
        self.opt_d = self.trainer.opt_d
        self.penalty = self.trainer.penalty
        self.aux_trainers: dict[str, GANTrainer] = {
            "stream_b4": self.stream_b4_trainer,
            "finite_b2": self.finite_b2_trainer,
        }
        self.aux_components: dict[str, Any] = {}

        pool_g = torch.Generator(device="cpu").manual_seed(_seed_int("sb:pool", seed))
        self.x_tr_cpu = sample_continuous_rgb32(256, pool_g, device="cpu")
        self.x_te_cpu = sample_continuous_rgb32(256, pool_g, device="cpu")
        self.x_tr_dev = self.x_tr_cpu.to(device)

        def _drng(t: str) -> torch.Generator:
            if components is not None:
                return components.streams.generator("data", component=t, purpose="training", device="cpu")
            return torch.Generator(device="cpu").manual_seed(_seed_int(t, seed))

        self.rng_stream = _drng("sb_stream_b4_data")
        self.batcher_b4 = _EpochBatcher(256, 4, _drng("sb_fin_b4_idx"))
        self.batcher_b2 = _EpochBatcher(256, 2, _drng("sb_fin_b2_idx"))
        self._batch_sequence_sha256 = hashlib.sha256(b"").hexdigest()

    @property
    def completed_steps(self) -> int:
        return int(self.trainer.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def step(self, *, collect_stats: bool = False) -> dict[str, Any]:
        xs_cpu = sample_continuous_rgb32(4, self.rng_stream, device="cpu")
        idx4 = self.batcher_b4.next_indices()
        idx2 = self.batcher_b2.next_indices()
        self._batch_sequence_sha256 = hashlib.sha256(
            bytes.fromhex(self._batch_sequence_sha256) + idx4.numpy().tobytes() + idx2.numpy().tobytes()
        ).hexdigest()
        out_4 = self.trainer.step(self.x_tr_dev[idx4.to(self.device)], collect_stats=collect_stats)
        out_s = self.stream_b4_trainer.step(xs_cpu.to(self.device), collect_stats=collect_stats)
        out_2 = self.finite_b2_trainer.step(self.x_tr_dev[idx2.to(self.device)], collect_stats=collect_stats)
        res: dict[str, Any] = {
            k: float(v.item()) if isinstance(v, torch.Tensor) and v.numel() == 1 else v for k, v in out_4.items()
        }
        res["stream_b4_loss_d"] = float(out_s["loss_d"].item()) if isinstance(out_s.get("loss_d"), torch.Tensor) else float(out_s.get("loss_d", 0.0))
        res["finite_b2_loss_d"] = float(out_2["loss_d"].item()) if isinstance(out_2.get("loss_d"), torch.Tensor) else float(out_2.get("loss_d", 0.0))
        return res

    def _sample(self, tr: GANTrainer, n: int, seed: int) -> torch.Tensor:
        w = tr.G.training
        tr.G.eval()
        try:
            eg = torch.Generator(device=self.device).manual_seed(int(seed))
            prior = unwrap_prior(tr.prior)
            with torch.no_grad():
                z = _sample_prior_eval(prior, n, eg)
                parts = [tr.G(z[s : s + 128]).float().cpu() for s in range(0, n, 128)]
            return torch.cat(parts, dim=0)
        finally:
            tr.G.train(w)

    def observe(self, *, n: int | None = None, seed: int = 10000) -> dict[str, Any]:
        eval_n = int(self.spec["eval_samples"] if n is None else n)
        return score_cap_small_batch_critic_generalization(
            self._sample(self.stream_b4_trainer, eval_n, seed + 11),
            self._sample(self.trainer, eval_n, seed + 23),
            self._sample(self.finite_b2_trainer, eval_n, seed + 37),
            x_tr=self.x_tr_cpu, x_te=self.x_te_cpu,
            critic_stream_b4=self.stream_b4_trainer.D,
            critic_finite_b4=self.trainer.D,
            critic_finite_b2=self.finite_b2_trainer.D,
            include_views=True,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "trainer_b4": self.trainer.state_dict(),
            "trainer_stream_b4": self.stream_b4_trainer.state_dict(),
            "trainer_b2": self.finite_b2_trainer.state_dict(),
            "rng_stream": self.rng_stream.get_state().clone(),
            "batcher_b4": self.batcher_b4.state_dict(),
            "batcher_b2": self.batcher_b2.state_dict(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.trainer.load_state_dict(state["trainer_b4"])
        self.stream_b4_trainer.load_state_dict(state["trainer_stream_b4"])
        self.finite_b2_trainer.load_state_dict(state["trainer_b2"])
        self.rng_stream.set_state(state["rng_stream"].clone())
        self.batcher_b4.load_state_dict(state["batcher_b4"])
        self.batcher_b2.load_state_dict(state["batcher_b2"])
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


# ---------------------------------------------------------------------------
# Task 7: slider_adapter_combined_stretch (Exp 7)
# ---------------------------------------------------------------------------


class _SpatialSliderDataLaw:
    def __init__(self, seed: int, device: torch.device, k_modes: int = 6) -> None:
        self.alpha_snr = math.sqrt(2.0) / float(SNR_RATIO)
        self.k_modes = int(k_modes)
        self.scale_in = math.sqrt(float(SLIDER_DIM) / float(self.k_modes))
        g = torch.Generator(device="cpu").manual_seed(_seed_int(f"slider7:law_k{self.k_modes}", seed))
        ys = torch.linspace(0.0, math.pi, SLIDER_SPATIAL)
        xs = torch.linspace(0.0, math.pi, SLIDER_SPATIAL)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        waves = [torch.ones_like(yy), torch.cos(xx), torch.cos(yy), torch.cos(xx) * torch.cos(yy), torch.sin(xx), torch.sin(yy)]
        in_cols = [(torch.randn((SLIDER_CHANNELS, 1, 1), generator=g) * waves[i % len(waves)].unsqueeze(0)).reshape(-1) for i in range(self.k_modes)]
        out_cols = [(torch.randn((SLIDER_CHANNELS, 1, 1), generator=g) * waves[(i + 2) % len(waves)].unsqueeze(0)).reshape(-1) for i in range(self.k_modes)]
        q_in, _ = torch.linalg.qr(torch.stack(in_cols, dim=1))
        q_out, _ = torch.linalg.qr(torch.stack(out_cols, dim=1))
        w_mid, _ = torch.linalg.qr(torch.randn((self.k_modes, self.k_modes), generator=g))
        bias = torch.randn((1, self.k_modes), generator=g) * 1.2
        v_out = q_out[:, : self.k_modes].T.contiguous()
        u0 = torch.randn((4096, self.k_modes), generator=g)
        calib = (0.5 * torch.tanh(u0) @ w_mid + bias) @ v_out
        v_out = v_out * (self.alpha_snr / calib.pow(2).mean().sqrt().clamp_min(1e-6))
        self.v_in = q_in[:, : self.k_modes].to(device=device, dtype=torch.float32)
        self.w_mid = w_mid.to(device=device, dtype=torch.float32)
        self.bias = bias.to(device=device, dtype=torch.float32)
        self.v_out = v_out.to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def delta_of(self, c: torch.Tensor) -> torch.Tensor:
        h = 0.5 * torch.tanh((c.reshape(c.shape[0], SLIDER_DIM) @ self.v_in) / float(self.scale_in)) @ self.w_mid + self.bias
        return (h @ self.v_out).reshape(c.shape[0], SLIDER_CHANNELS, SLIDER_SPATIAL, SLIDER_SPATIAL)

    @torch.no_grad()
    def sample_pairs(self, n: int, rng: torch.Generator, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        u = torch.randn((int(n), self.k_modes), generator=rng, device="cpu", dtype=torch.float32).to(device)
        c_sig = (u @ self.v_in.T).reshape(int(n), SLIDER_CHANNELS, SLIDER_SPATIAL, SLIDER_SPATIAL) * float(self.scale_in)
        raw_t = torch.randn((int(n), SLIDER_CHANNELS, SLIDER_SPATIAL, SLIDER_SPATIAL), generator=rng, device="cpu", dtype=torch.float32).to(device)
        tex = F.avg_pool2d(raw_t, kernel_size=3, stride=1, padding=1)
        tex = tex / tex.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)
        c = c_sig + 0.05 * tex
        return c, self.delta_of(c)


class _HookLoRABottleneckAdapter(nn.Module):
    def __init__(self, z_dim: int = 4) -> None:
        super().__init__()
        self.down = nn.Linear(SLIDER_DIM, SLIDER_RANK, bias=False)
        self.mid1 = nn.Linear(SLIDER_RANK + int(z_dim), 32)
        self.mid2 = nn.Linear(32, SLIDER_RANK)
        self.up = nn.Linear(SLIDER_RANK, SLIDER_DIM, bias=False)
        self._current_z: torch.Tensor | None = None

    def compute_delta(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        b = h.shape[0]
        u = self.mid2(F.silu(self.mid1(torch.cat((self.down(h.reshape(b, SLIDER_DIM)), z), dim=-1))))
        return self.up(u).reshape(h.shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("_HookLoRABottleneckAdapter.forward() is intentionally bypassed")


class _FrozenSliderBackbone(nn.Module):
    def __init__(self, seed: int = 7070) -> None:
        super().__init__()
        q, _ = torch.linalg.qr(torch.randn((SLIDER_CHANNELS, SLIDER_CHANNELS), generator=torch.Generator(device="cpu").manual_seed(int(seed))))
        self.base = nn.Conv2d(SLIDER_CHANNELS, SLIDER_CHANNELS, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(SLIDER_CHANNELS, SLIDER_CHANNELS, kernel_size=1, bias=False)
        with torch.no_grad():
            self.base.weight.copy_(q.reshape(SLIDER_CHANNELS, SLIDER_CHANNELS, 1, 1))
            self.out_proj.weight.copy_(q.T.contiguous().reshape(SLIDER_CHANNELS, SLIDER_CHANNELS, 1, 1))
        for p in self.parameters():
            p.requires_grad_(False)
        self._hook_handle: Any = None

    def attach_adapter(self, adapter: _HookLoRABottleneckAdapter) -> None:
        def _hook(_mod: nn.Module, _inp: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
            if adapter._current_z is None:
                raise RuntimeError("adapter._current_z must be set before calling frozen backbone")
            return out + adapter.compute_delta(out, adapter._current_z)

        self._hook_handle = self.base.register_forward_hook(_hook)

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.base(c))


class _BalancedSpatialCondGenerator(nn.Module):
    def __init__(self, z_dim: int = 4) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(SLIDER_CHANNELS + int(z_dim), 64, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.mid = nn.Sequential(nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 256), nn.SiLU())
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(64, SLIDER_CHANNELS, 4, stride=2, padding=1),
        )

    def forward(self, cz_map: torch.Tensor) -> torch.Tensor:
        h = self.enc(cz_map)
        h = self.mid(h.reshape(h.shape[0], -1)).reshape(h.shape)
        return self.dec(h)


class _WideNormlessCondConv3x3Critic(nn.Module):
    def __init__(self, base_channels: int = 128) -> None:
        super().__init__()
        c = int(base_channels)
        self.conv0 = nn.Conv2d(SLIDER_CHANNELS * 2, c, 3, stride=1, padding=1)
        self.conv1 = nn.Conv2d(c, c, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, stride=2, padding=1)
        self.act = nn.LeakyReLU(0.2)
        self.head = nn.Linear(c, 1)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.act(self.conv0(torch.cat((x, c), dim=1)))
        h = self.act(self.conv1(h))
        h = self.act(self.conv2(h))
        return self.head(h.mean(dim=(-2, -1)))


def score_slider_adapter_combined_stretch(
    comb_pred: torch.Tensor,
    comb_true: torch.Tensor,
    ctrl_pred: torch.Tensor,
    ctrl_true: torch.Tensor,
    *,
    d_tr: torch.Tensor,
    d_te: torch.Tensor,
    d_fk: torch.Tensor,
    comb_overshoot: float,
    comb_slope: float,
    comb_min_ss: float,
    ctrl_slope: float,
    include_views: bool = False,
) -> dict[str, Any]:
    def _spatial_err(p: torch.Tensor, t: torch.Tensor) -> tuple[float, float, float, float, float]:
        pf = p.detach().cpu().float()
        tf = t.detach().cpu().float()
        ff = float(torch.isfinite(pf).float().mean().item())
        if ff < 1.0:
            return ff, float("inf"), -1.0, float("inf"), float("inf")
        nc, nz = int(pf.shape[0]), int(pf.shape[1])
        p_flat = pf.reshape(nc, nz, -1)
        t_flat = tf.reshape(nc, -1)
        t_exp = t_flat.unsqueeze(1).expand_as(p_flat)
        rel_err = float((p_flat - t_exp).norm().item() / max(float(t_exp.norm().item()), 1e-8))
        cos = float(F.cosine_similarity(p_flat, t_exp, dim=-1).mean().item())
        p_mean = p_flat.mean(dim=1)
        sp_r, or_r = [], []
        for i in range(nc):
            cent = p_flat[i] - p_mean[i : i + 1]
            td = t_flat[i : i + 1]
            t_rms = max(float(td.pow(2).mean().sqrt().item()), 1e-8)
            u = td / td.norm().clamp_min(1e-8)
            sp_r.append(float(cent.pow(2).mean().sqrt().item()) / t_rms)
            or_r.append(float((cent - (cent @ u.T) * u).pow(2).mean().sqrt().item()) / t_rms)
        return ff, rel_err, cos, float(sum(sp_r) / len(sp_r)), float(sum(or_r) / len(or_r))

    ff_c, err_c, cos_c, sp_c, or_c = _spatial_err(comb_pred, comb_true)
    ff_r, err_r, cos_r, _, _ = _spatial_err(ctrl_pred, ctrl_true)
    r_v, acc_gap = _scale_invariant_rv(d_tr, d_te, d_fk)
    metrics = {
        "finite_fraction": float(min(ff_c, ff_r)),
        "combined_rel_delta_l2_err": err_c,
        "combined_delta_cos": cos_c,
        "combined_r_v": r_v,
        "combined_acc_gap": acc_gap,
        "combined_spurious_z_spread_ratio": sp_c,
        "combined_orth_z_spread_ratio": or_c,
        "combined_overshoot_frac": float(comb_overshoot),
        "combined_critic_slope_med": float(comb_slope),
        "combined_min_step_scale_while_err_ge_0_40": float(comb_min_ss),
        "ctrl_rel_delta_l2_err": err_r,
        "ctrl_delta_cos": cos_r,
        "ctrl_critic_slope_med": float(ctrl_slope),
    }
    passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["slider_adapter_combined_stretch"])
    out: dict[str, Any] = {
        "metrics": metrics, "margins": margins, "min_margin": min_margin, "passed": passed, "failed_bounds": failed,
    }
    if include_views:
        basis = torch.eye(SLIDER_DIM, 2, dtype=torch.float32)
        out["views"] = [
            {"kind": "scatter", "title": "Combined Hook-LoRA (edit proj)", "target": _project_2d(comb_true, basis), "samples": _project_2d(comb_pred[:, 0], basis)},
            {"kind": "scatter", "title": "Balanced Control (edit proj)", "target": _project_2d(ctrl_true, basis), "samples": _project_2d(ctrl_pred[:, 0], basis)},
        ]
    return out


class _CombinedSliderFixture:
    api_components = ("Recipe", "MoGParticlePrior", "UpdatePolicy", "InputNoise", "bind_formulation_records")

    def __init__(self, spec: dict[str, Any], recipe: Recipe, device: torch.device, seed: int, limit: int, components: Any) -> None:
        self.task_id = "slider_adapter_combined_stretch"
        self.spec = deepcopy(spec)
        self.recipe = recipe
        self.device = device
        self.seed = int(seed)
        self.limit = int(limit)
        z_dim = int(recipe.z_dim)
        self.law = _SpatialSliderDataLaw(seed=seed, device=device)

        # Primary combined arm (B=2, N=64 finite, direct high-SNR, hook-injected zero-init LoRA)
        self.backbone = _FrozenSliderBackbone(seed=7070 + seed).to(device)
        self.adapter = _init_module(_HookLoRABottleneckAdapter(z_dim=z_dim), device=device, seed=seed, tag="s7_comb_G", components=components)
        with torch.no_grad():
            self.adapter.up.weight.zero_()
        self.backbone.attach_adapter(self.adapter)
        d_comb = _init_module(_WideNormlessCondConv3x3Critic(128), device=device, seed=seed, tag="s7_comb_D", components=components)
        self.comb_arm = _ComponentArm(
            recipe=recipe, gen=self.adapter, disc=d_comb, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="s7_comb", components=components,
            extra_modules={"backbone": self.backbone},
        )

        # Control arm (B=16 streaming residual balanced encoder-decoder)
        ctrl_recipe = recipe.replace(batch_size=16)
        g_ctrl = _init_module(_BalancedSpatialCondGenerator(z_dim=z_dim), device=device, seed=seed, tag="s7_ctrl_G", components=components)
        d_ctrl = _init_module(_WideNormlessCondConv3x3Critic(128), device=device, seed=seed, tag="s7_ctrl_D", components=components)
        self.ctrl_arm = _ComponentArm(
            recipe=ctrl_recipe, gen=g_ctrl, disc=d_ctrl, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="s7_ctrl", components=components,
        )

        self.trainer = None
        self.G = self.comb_arm.G
        self.D = self.comb_arm.D
        self.prior = self.comb_arm.prior
        self.opt_g = self.comb_arm.opt_g
        self.opt_d = self.comb_arm.opt_d
        self.penalty = self.comb_arm.penalty
        self.aux_trainers: dict[str, GANTrainer] = {}
        self.aux_components: dict[str, _ComponentArm] = {"ctrl": self.ctrl_arm}

        pool_g = torch.Generator(device="cpu").manual_seed(_seed_int("s7:pool", seed))
        self.c_train, self.d_train = self.law.sample_pairs(64, pool_g, device=device)
        self.c_test, self.d_test = self.law.sample_pairs(int(spec["eval_samples"]), pool_g, device=device)
        self.c_probe, self.d_probe = self.c_test[:8].clone(), self.d_test[:8].clone()
        self.z_probe = torch.randn((8, z_dim), generator=pool_g).to(device)

        def _drng(t: str) -> torch.Generator:
            if components is not None:
                return components.streams.generator("data", component=t, purpose="training", device="cpu")
            return torch.Generator(device="cpu").manual_seed(_seed_int(t, seed))

        self.batcher_d = _EpochBatcher(64, int(recipe.batch_size), _drng("s7_fin_d"))
        self.batcher_g = _EpochBatcher(64, int(recipe.batch_size), _drng("s7_fin_g"))
        self.rng_ctrl = _drng("s7_ctrl_stream")

        self.ov_steps = 0
        self.meas_steps = 0
        self.min_ss_overall = 1.0
        self.min_ss_while_unconv = 1.0
        self._batch_sequence_sha256 = hashlib.sha256(b"").hexdigest()

    @property
    def completed_steps(self) -> int:
        return int(self.comb_arm.policy.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def _forward_comb(self, z: torch.Tensor, c: torch.Tensor, tr: bool) -> torch.Tensor:
        self.adapter._current_z = z
        try:
            return self.comb_arm.call_gen(self.backbone, c, in_training_step=tr)
        finally:
            self.adapter._current_z = None

    def _forward_ctrl(self, z: torch.Tensor, c: torch.Tensor, tr: bool) -> torch.Tensor:
        zm = z.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, SLIDER_SPATIAL, SLIDER_SPATIAL)
        return self.ctrl_arm.call_gen(self.ctrl_arm.G, torch.cat((c, zm), dim=1), in_training_step=tr)

    @torch.no_grad()
    def _probe_delta(self) -> torch.Tensor:
        w = self.adapter.training
        self.adapter.eval()
        self.backbone.eval()
        try:
            return (self._forward_comb(self.z_probe, self.c_probe, False) - self.c_probe).float()
        finally:
            self.adapter.train(w)
            self.backbone.train(w)

    def step(self) -> dict[str, Any]:
        pre = self._probe_delta()
        id_d = self.batcher_d.next_indices()
        id_g = self.batcher_g.next_indices()
        c_ctrl_d, d_ctrl_d = self.law.sample_pairs(16, self.rng_ctrl, device=self.device)
        c_ctrl_g, d_ctrl_g = self.law.sample_pairs(16, self.rng_ctrl, device=self.device)
        self._batch_sequence_sha256 = hashlib.sha256(
            bytes.fromhex(self._batch_sequence_sha256) + id_d.numpy().tobytes() + id_g.numpy().tobytes()
        ).hexdigest()

        idd, idg = id_d.to(self.device), id_g.to(self.device)
        out_c = self.comb_arm.step(
            self.c_train[idd] + self.d_train[idd], self.c_train[idd],
            self.c_train[idg] + self.d_train[idg], self.c_train[idg],
            gen_fn=self._forward_comb,
        )
        out_r = self.ctrl_arm.step(
            d_ctrl_d, c_ctrl_d, d_ctrl_g, c_ctrl_g, gen_fn=self._forward_ctrl,
        )
        post = self._probe_delta()
        self.meas_steps += 1
        target_rms = float(self.law.alpha_snr)
        if not torch.isfinite(post).all():
            self.ov_steps += 1
        else:
            d_rms = float((post - pre).pow(2).mean().sqrt().item())
            y0_rms = float(pre.pow(2).mean().sqrt().item())
            y1_rms = float(post.pow(2).mean().sqrt().item())
            if y0_rms > target_rms and y1_rms < y0_rms:
                cf = min(1.0, (y0_rms - y1_rms) / max(1e-12, d_rms))
                trust = target_rms + cf * (y0_rms - target_rms)
            else:
                trust = target_rms
            emp_push = float((pre.mean(dim=0) - self.d_probe.float().mean(dim=0)).pow(2).mean().sqrt().item() / max(target_rms, 1e-8))
            if d_rms / max(trust, 1e-8) > 1.5 * (0.045 + 0.16 * min(1.5, emp_push)):
                self.ov_steps += 1
        cur_ss = float(getattr(getattr(self.comb_arm.opt_d, "record", None), "_step_scale", 1.0))
        self.min_ss_overall = min(self.min_ss_overall, cur_ss)
        return {**out_c, "ctrl_loss_d": out_r["loss_d"], "comb_step_scale": cur_ss}

    def observe(self, *, n: int | None = None, seed: int = 10000) -> dict[str, Any]:
        n_c = min(int(self.spec["eval_samples"] if n is None else n), int(self.c_test.shape[0]))
        n_z = 16
        c_te = self.c_test[:n_c]
        d_te = self.d_test[:n_c]
        eg = torch.Generator(device=self.device).manual_seed(int(seed) + 19)

        was_a, was_g = self.adapter.training, self.ctrl_arm.G.training
        self.adapter.eval()
        self.backbone.eval()
        self.ctrl_arm.G.eval()
        try:
            with torch.no_grad():
                z = _sample_prior_eval(self.comb_arm.prior, n_c * n_z, eg)
                c_rep = c_te.unsqueeze(1).expand(n_c, n_z, SLIDER_CHANNELS, SLIDER_SPATIAL, SLIDER_SPATIAL).reshape(n_c * n_z, SLIDER_CHANNELS, SLIDER_SPATIAL, SLIDER_SPATIAL)
                pred_c = (self._forward_comb(z, c_rep, False) - c_rep).float().reshape(n_c, n_z, SLIDER_CHANNELS, SLIDER_SPATIAL, SLIDER_SPATIAL)

                z2 = _sample_prior_eval(self.ctrl_arm.prior, n_c * n_z, eg)
                pred_r = self._forward_ctrl(z2, c_rep, False).float().reshape(n_c, n_z, SLIDER_CHANNELS, SLIDER_SPATIAL, SLIDER_SPATIAL)

                was_d = self.comb_arm.D.training
                self.comb_arm.D.eval()
                try:
                    n_p = min(32, n_c)
                    d_tr_l = self.comb_arm.D(self.c_train[:n_p] + self.d_train[:n_p], self.c_train[:n_p]).float().reshape(-1).cpu()
                    d_te_l = self.comb_arm.D(c_te[:n_p] + d_te[:n_p], c_te[:n_p]).float().reshape(-1).cpu()
                    d_fk_l = self.comb_arm.D(c_te[:n_p] + pred_c[:n_p, 0], c_te[:n_p]).float().reshape(-1).cpu()
                finally:
                    self.comb_arm.D.train(was_d)
            sc = _exact_critic_slope_median(self.comb_arm.D, c_te + d_te, c_te + pred_c[:, 0], c_a=c_te, c_b=c_te, max_samples=min(16, n_c))
            sr = _exact_critic_slope_median(self.ctrl_arm.D, d_te, pred_r[:, 0], c_a=c_te, c_b=c_te, max_samples=min(16, n_c))
        finally:
            self.adapter.train(was_a)
            self.backbone.train(was_a)
            self.ctrl_arm.G.train(was_g)

        rel_err = float((pred_c - d_te.unsqueeze(1)).norm().item() / max(float(d_te.unsqueeze(1).expand_as(pred_c).norm().item()), 1e-8))
        if rel_err >= 0.40:
            self.min_ss_while_unconv = min(self.min_ss_while_unconv, self.min_ss_overall)
        return score_slider_adapter_combined_stretch(
            pred_c, d_te, pred_r, d_te,
            d_tr=d_tr_l, d_te=d_te_l, d_fk=d_fk_l,
            comb_overshoot=float(self.ov_steps) / float(max(1, self.meas_steps)),
            comb_slope=sc,
            comb_min_ss=self.min_ss_while_unconv,
            ctrl_slope=sr,
            include_views=True,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "comb_arm": self.comb_arm.state_dict(),
            "ctrl_arm": self.ctrl_arm.state_dict(),
            "batcher_d": self.batcher_d.state_dict(),
            "batcher_g": self.batcher_g.state_dict(),
            "rng_ctrl": self.rng_ctrl.get_state().clone(),
            "ov_steps": int(self.ov_steps),
            "meas_steps": int(self.meas_steps),
            "min_ss_overall": float(self.min_ss_overall),
            "min_ss_while_unconv": float(self.min_ss_while_unconv),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.comb_arm.load_state_dict(state["comb_arm"])
        self.ctrl_arm.load_state_dict(state["ctrl_arm"])
        self.batcher_d.load_state_dict(state["batcher_d"])
        self.batcher_g.load_state_dict(state["batcher_g"])
        self.rng_ctrl.set_state(state["rng_ctrl"].clone())
        self.ov_steps = int(state["ov_steps"])
        self.meas_steps = int(state["meas_steps"])
        self.min_ss_overall = float(state["min_ss_overall"])
        self.min_ss_while_unconv = float(state["min_ss_while_unconv"])
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


# ---------------------------------------------------------------------------
# Factory & Oracle / Destructive Scorer Controls (All 7 Tasks)
# ---------------------------------------------------------------------------


def build_case(
    task_id: str,
    *,
    device: str | torch.device = "cpu",
    seed: int = DEFAULT_SEED,
    max_steps: int | None = None,
    components: Any = None,
    recipe_name: str = "unified_v21",
    spec_override: dict[str, Any] | None = None,
) -> Any:
    if task_id not in SPECS:
        raise ValueError(f"unknown slider_coverage task_id: {task_id!r}")
    spec = deepcopy(SPECS[task_id] if spec_override is None else spec_override)
    dev = torch.device(device)
    limit = int(spec["steps"] if max_steps is None else max_steps)
    if components is not None:
        recipe = components.recipe
    else:
        res = spec["resources"]
        recipe = get_recipe(
            recipe_name,
            z_dim=int(res["z_dim"]),
            num_particles=int(res["num_particles"]),
            batch_size=int(res["batch_size"]),
            total_steps=limit,
            prior_kind=str(spec["prior"]["kind"]),
            standardize=bool(spec["prior"]["standardize"]),
        )
    builders = {
        "cap_cond_carrier_lockdown": _CarrierLockdownFixture,
        "cap_cond_fiber_bipolar_det": _BipolarDetFixture,
        "cap_cond_secant_and_thermal": _SecantThermalFixture,
        "cap_highd_cond_fiber_bank": _HighDFiberBankFixture,
        "cap_cond_finite_sample_memorization": _CondFiniteSampleFixture,
        "cap_small_batch_critic_generalization": _SmallBatchGenFixture,
        "slider_adapter_combined_stretch": _CombinedSliderFixture,
    }
    with construction_rng(int(seed), dev):
        return builders[task_id](spec, recipe, dev, int(seed), limit, components)


def oracle_controls(seed: int = DEFAULT_SEED) -> dict[str, dict[str, Any]]:
    """Deterministic oracle PASS and destructive FAIL controls for all 7 scorers."""
    controls: dict[str, dict[str, Any]] = {}
    g = torch.Generator(device="cpu").manual_seed(_seed_int("oracle_controls", seed))
    cpu = torch.device("cpu")

    def _rec(name: str, res: dict[str, Any], expected: bool) -> None:
        controls[name] = {
            "expected_pass": bool(expected),
            "passed": bool(res["passed"]),
            "failed_bounds": list(res["failed_bounds"]),
        }

    # 1. cap_cond_carrier_lockdown
    law1 = _NonlinearDeltaLaw(64, seed=seed, device=cpu)
    _, d1_t, d1_noisy = law1.sample_batch(64, g, device=cpu)
    _rec("carrier_oracle_pass", score_cap_cond_carrier_lockdown(d1_noisy, d1_t, d1_noisy, d1_t, direct_min_ss=1.0, direct_slope=0.35, residual_slope=0.35), True)
    _rec("carrier_lockdown_fail", score_cap_cond_carrier_lockdown(d1_noisy, d1_t, d1_noisy, d1_t, direct_min_ss=0.15, direct_slope=0.35, residual_slope=0.35), False)
    _rec("carrier_zero_edit_fail", score_cap_cond_carrier_lockdown(torch.zeros_like(d1_t), d1_t, d1_noisy, d1_t, direct_min_ss=1.0, direct_slope=0.35, residual_slope=0.35), False)

    # 2. cap_cond_fiber_bipolar_det
    law4b = _DeterministicEditLaw4B(64, "shared_edit", seed=seed, device=cpu)
    _, t4b = law4b.sample_batch(8, g, device=cpu)
    oracle4b = t4b.unsqueeze(1).expand(8, 16, 64).clone()
    orth = torch.randn((8, 1, 64), generator=g)
    orth = orth / orth.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    signs = torch.where(torch.arange(16) < 8, 1.0, -1.0).reshape(1, 16, 1)
    split4b = oracle4b + 0.30 * law4b.alpha_snr * signs * orth
    _rec("bipolar_oracle_pass", score_cap_cond_fiber_bipolar_det(oracle4b, t4b, oracle4b, t4b, const_slope=0.3, nl_slope=0.3), True)
    _rec("bipolar_z_split_fail", score_cap_cond_fiber_bipolar_det(split4b, t4b, oracle4b, t4b, const_slope=0.3, nl_slope=0.3), False)
    _rec("bipolar_dead_critic_fail", score_cap_cond_fiber_bipolar_det(oracle4b, t4b, oracle4b, t4b, const_slope=0.0, nl_slope=0.3), False)

    # 3. cap_cond_secant_and_thermal
    r4 = _sample_ring(4, 256, g, device=cpu)
    r8 = _sample_ring(8, 256, g, device=cpu)
    th_r = torch.randn((512, 2), generator=g) * float(THERMAL_COND_FIBER_STD)
    th_me = torch.zeros((32, 2))
    _rec("secant_thermal_oracle_pass", score_cap_cond_secant_and_thermal(r4, r4, r8, r8, th_r, th_me, cond_overshoot=0.0, cond_max_delta_rel=0.4, cond_slope=0.3, hook_overshoot=0.0, hook_max_delta_rel=0.4, hook_slope=0.3, thermal_late_ptp=0.01, thermal_late_jitter=0.002), True)
    _rec("secant_overshoot_fail", score_cap_cond_secant_and_thermal(r4, r4, r8, r8, th_r, th_me, cond_overshoot=0.30, cond_max_delta_rel=3.5, cond_slope=0.3, hook_overshoot=0.0, hook_max_delta_rel=0.4, hook_slope=0.3, thermal_late_ptp=0.01, thermal_late_jitter=0.002), False)
    _rec("thermal_chatter_fail", score_cap_cond_secant_and_thermal(r4, r4, r8, r8, th_r, th_me, cond_overshoot=0.0, cond_max_delta_rel=0.4, cond_slope=0.3, hook_overshoot=0.0, hook_max_delta_rel=0.4, hook_slope=0.3, thermal_late_ptp=0.25, thermal_late_jitter=0.08), False)

    # 4. cap_highd_cond_fiber_bank
    law4a = _Isometric4DFiberLaw(16, 32, seed=seed, device=cpu)
    u4a = torch.randn((64, 4), generator=g)
    dr4a = law4a.drift_4d(u4a)
    t_idx = torch.topk(u4a.norm(dim=1), 16).indices
    # Orthonormal-covariance zero-mean noise for exact oracle eigvals=1.0
    z_o = torch.randn((64, 32, 4), generator=g)
    z_o = z_o - z_o.mean(dim=1, keepdim=True)
    cov_z = (z_o.reshape(-1, 4).T @ z_o.reshape(-1, 4)) / float(64 * 31)
    evals, evecs = torch.linalg.eigh(cov_z)
    whiten = evecs @ torch.diag(evals.clamp_min(1e-6).rsqrt()) @ evecs.T
    p4a_ok = dr4a.unsqueeze(1) + (z_o @ whiten) * float(FIBER_STD_4A)
    p4a_bad = dr4a.unsqueeze(1) + (z_o @ whiten) * float(FIBER_STD_4A) * 3.0
    _rec("highd_bank_oracle_pass", score_cap_highd_cond_fiber_bank(p4a_ok, dr4a, t_idx, p4a_ok, dr4a, t_idx, hiboth_slope=0.3, hidx_slope=0.3), True)
    _rec("highd_bank_inflated_cov_fail", score_cap_highd_cond_fiber_bank(p4a_bad, dr4a, t_idx, p4a_ok, dr4a, t_idx, hiboth_slope=0.3, hidx_slope=0.3), False)

    # 5 & 6. RGB32 memorization & small-batch controls (reusing cached ref)
    x_tr, c_tr = sample_cond_continuous_rgb32(128, g, device="cpu")
    x_te, c_te = sample_cond_continuous_rgb32(256, g, device="cpu")
    x_fk, c_fk = sample_cond_continuous_rgb32(256, g, device="cpu")
    lg_ok = (torch.full((64,), 0.4), torch.full((64,), 0.35), torch.full((64,), -0.4))
    lg_mem = (torch.full((64,), 2.0), torch.full((64,), -0.5), torch.full((64,), -0.5))
    _rec("cond_fsm_oracle_pass", score_cap_cond_finite_sample_memorization(x_fk, x_fk, x_fk, x_tr=x_tr, c_tr=c_tr, x_te=x_te, c_te=c_te, c_eval=c_fk, logits_override={"a": lg_ok, "b": lg_ok, "c": lg_ok}, slope_override={"a": 0.3, "b": 0.3, "c": 0.3}), True)
    _rec("cond_fsm_memorized_fail", score_cap_cond_finite_sample_memorization(x_fk, x_fk, x_tr.repeat(2, 1, 1, 1), x_tr=x_tr, c_tr=c_tr, x_te=x_te, c_te=c_te, c_eval=c_fk, logits_override={"a": lg_ok, "b": lg_ok, "c": lg_mem}, slope_override={"a": 0.3, "b": 0.3, "c": 0.3}), False)
    _rec("small_batch_oracle_pass", score_cap_small_batch_critic_generalization(x_fk, x_fk, x_fk, x_tr=x_tr, x_te=x_te, logits_override={"stream_b4": lg_ok, "finite_b4": lg_ok, "finite_b2": lg_ok}, slope_override={"stream_b4": 0.3, "finite_b4": 0.3, "finite_b2": 0.3}), True)
    _rec("small_batch_copy_fail", score_cap_small_batch_critic_generalization(x_fk, x_fk, x_tr.repeat(2, 1, 1, 1), x_tr=x_tr, x_te=x_te, logits_override={"stream_b4": lg_ok, "finite_b4": lg_ok, "finite_b2": lg_mem}, slope_override={"stream_b4": 0.3, "finite_b4": 0.3, "finite_b2": 0.3}), False)

    # 7. slider_adapter_combined_stretch
    law7 = _SpatialSliderDataLaw(seed=seed, device=cpu)
    _, d7_t = law7.sample_pairs(8, g, device=cpu)
    p7_ok = d7_t.unsqueeze(1).expand(8, 8, SLIDER_CHANNELS, SLIDER_SPATIAL, SLIDER_SPATIAL).clone()
    _rec("slider7_oracle_pass", score_slider_adapter_combined_stretch(p7_ok, d7_t, p7_ok, d7_t, d_tr=lg_ok[0], d_te=lg_ok[1], d_fk=lg_ok[2], comb_overshoot=0.0, comb_slope=0.3, comb_min_ss=1.0, ctrl_slope=0.3), True)
    _rec("slider7_memorized_fail", score_slider_adapter_combined_stretch(p7_ok, d7_t, p7_ok, d7_t, d_tr=lg_mem[0], d_te=lg_mem[1], d_fk=lg_mem[2], comb_overshoot=0.0, comb_slope=0.3, comb_min_ss=1.0, ctrl_slope=0.3), False)
    _rec("slider7_lockdown_fail", score_slider_adapter_combined_stretch(p7_ok, d7_t, p7_ok, d7_t, d_tr=lg_ok[0], d_te=lg_ok[1], d_fk=lg_ok[2], comb_overshoot=0.0, comb_slope=0.3, comb_min_ss=0.15, ctrl_slope=0.3), False)
    return controls
