"""Public-API Cross-Family Forge tasks for 3D-Tensor ([B, L, D]) & Sequence-Transformer Laws.

Implements seven self-contained, strictly public-API benchmarks (protocol seed 0,
``particlegan.init.deterministic_orthogonal_``, isolated checkpointed RNGs, oracle &
destructive scorer controls, and actual-training GIF views) isolating Laws 2-5
behaviors on native 3D ``[B, L, D]`` sequence tensors, pure zero-norm 1D-RoPE
Transformers, high-cardinality multi-token discrete conditioning, sparse high-D
one-hot targets, discrete-conditioned equilibrium settling, and attention-bound
probe-count compute economy:

Tier 1 Required:
  1. ``cap_3d_tensor_reshape_and_op_parity`` -- Theme 6: Exact isomorphic 3D [B,16,16]
     Conv1d(k=1) vs flat 2D [B,256] Linear parity (Principle A / Law 4.1b).
  2. ``cap_3d_discrete_cond_diversity`` -- Finding 1 [P0]: High-cardinality multi-token
     discrete conditioning int64[B,16] preserving bimodal z-diversity (Law 3.3a / Principle B).
  3. ``cap_3d_transformer_margin_saturation`` -- Finding 2 [P0]: Pure zero-norm 1D-RoPE
     Transformer critic at high Euclidean radius R=22.6 vs unit R=1.0 (Law 2.1 / Principle A).

Tier 2 Stretch:
  4. ``cap_3d_sparse_critic_revival`` -- Finding 3 [P1]: Sparse high-D 3D [B,36,128] (4608D)
     & flat [B,1536] one-hot critic non-degeneracy revival (Law 2.1).
  5. ``cap_3d_discrete_thermal_settling`` -- Finding 4 [P2]: Discrete-conditioned 3D [B,16,8]
     (128D > 64) equilibrium settling across low-card, multi-token, and uncond arms (Law 4.2).
  6. ``cap_3d_seq_probe_efficiency`` -- Finding 5 [P2]: Attention-bound 1D-RoPE Transformer
     probe-count cliff below vs above 1024D with stateless exact-RoR fidelity (Law 5.1 / 2.3).
  7. ``cap_3d_small_strata_dispersion`` -- Small discrete strata (n_c = 4, K = 16, B = 64)
     on 3D [B,4,6] (24D <= 64) isolating diagonal-leakage repulsion collapse (Law 3.3a / Principle B).
  8. ``cap_3d_mixed_cond_stratum_scaling`` -- Mixed continuous + high-cardinality discrete
     conditioning (K = 256 vs K = 2 on 3D [B,3,4]) isolating O(S_batch) op-dispatch blowup (Law 5.1).

Tier 4 Stretch:
  9. ``seq3d_bytegan_transformer_stretch`` -- Compound mini-ParticleLLM 3D [B,32,16]
     zero-norm 1D-RoPE Transformer ByteGAN with int64[B,32] multi-token conditioning.
"""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import hashlib
import math
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode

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
)
from particlegan.optim.constraint_geometry import constraint_geometry_backward
from particlegan.priors import ManipulatedPrior

from .reproducibility import DEFAULT_SEED, construction_rng

VERSION = "sequence-3d-v1"
_CHECKPOINT_SCHEMA_VERSION = 1

TASKS: tuple[str, ...] = (
    "cap_3d_tensor_reshape_and_op_parity",
    "cap_3d_discrete_cond_diversity",
    "cap_3d_transformer_margin_saturation",
    "cap_3d_sparse_critic_revival",
    "cap_3d_discrete_thermal_settling",
    "cap_3d_seq_probe_efficiency",
    "cap_3d_small_strata_dispersion",
    "cap_3d_mixed_cond_stratum_scaling",
    "seq3d_bytegan_transformer_stretch",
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
    "unified_v22",
    "r4_autograd_critic",
    "cond_fiber",
    "minimal",
    "axiom",
    "axiom_v7",
    "wfr_core",
})

# ---------------------------------------------------------------------------
# Frozen Task Specifications & Problem-Only Numerical Thresholds
# ---------------------------------------------------------------------------

THRESHOLDS: dict[str, list[list[Any]]] = {
    "cap_3d_tensor_reshape_and_op_parity": [
        ["finite_fraction", "==", 1.0],
        ["output_shape_preserved", "==", 1.0],
        ["seq3d_modes", "==", 16],
        ["seq3d_hq", ">=", 0.85],
        ["seq3d_sw1", "<=", 0.12],
        ["flat2d_modes", "==", 16],
        ["flat2d_hq", ">=", 0.85],
        ["flat2d_sw1", "<=", 0.12],
        ["sw1_abs_diff", "<=", 0.025],
        ["critic_slope_parity_log2", "<=", 0.50],
    ],
    "cap_3d_discrete_cond_diversity": [
        ["finite_fraction", "==", 1.0],
        ["output_shape_preserved", "==", 1.0],
        ["hc_cond_template_cos", ">=", 0.90],
        ["hc_cond_mode_hq", ">=", 0.85],
        ["hc_cond_z_diversity_ratio", ">=", 0.65],
        ["hc_cond_sign_balance", ">=", 0.30],
        ["hc_critic_slope_med", ">=", 0.01],
        ["lc_cond_mode_hq", ">=", 0.85],
        ["lc_cond_z_diversity_ratio", ">=", 0.65],
    ],
    "cap_3d_transformer_margin_saturation": [
        ["finite_fraction", "==", 1.0],
        ["output_shape_preserved", "==", 1.0],
        ["hr_modes", "==", 16],
        ["hr_seq_hq", ">=", 0.85],
        ["hr_mass_tv", "<=", 0.15],
        ["hr_margin_p95", "<=", 6.0],
        ["hr_logit_sat_frac", "<=", 0.15],
        ["hr_whitened_slope_med", ">=", 0.05],
        ["hr_whitened_slope_p95", "<=", 8.0],
        ["hr_logit_gauge_abs", "<=", 1.5],
        ["ur_modes", "==", 16],
        ["ur_seq_hq", ">=", 0.85],
        ["ur_whitened_slope_med", ">=", 0.05],
        ["scale_pair_margin_ratio", "<=", 3.0],
    ],
    "cap_3d_sparse_critic_revival": [
        ["finite_fraction", "==", 1.0],
        ["output_shape_preserved", "==", 1.0],
        ["s01_token_peak_acc", ">=", 0.80],
        ["s01_active_peak_height", ">=", 0.65],
        ["s01_cond_pattern_acc", ">=", 0.85],
        ["s01_critic_whitened_slope_med", ">=", 0.01],
        ["pm1_token_peak_acc", ">=", 0.80],
        ["pm1_active_peak_height", ">=", 0.50],
        ["pm1_cond_pattern_acc", ">=", 0.85],
        ["pm1_critic_whitened_slope_med", ">=", 0.01],
    ],
    "cap_3d_discrete_thermal_settling": [
        ["finite_fraction", "==", 1.0],
        ["output_shape_preserved", "==", 1.0],
        ["lc_mean_err", "<=", 0.10],
        ["lc_cov_err", "<=", 0.25],
        ["lc_late_mean_ptp", "<=", 0.05],
        ["lc_late_step_jitter_rms", "<=", 0.012],
        ["mt_mean_err", "<=", 0.10],
        ["mt_cov_err", "<=", 0.25],
        ["mt_late_mean_ptp", "<=", 0.05],
        ["mt_late_step_jitter_rms", "<=", 0.012],
        ["uc_mean_err", "<=", 0.10],
        ["uc_cov_err", "<=", 0.25],
        ["uc_late_mean_ptp", "<=", 0.05],
        ["uc_late_step_jitter_rms", "<=", 0.012],
    ],
    "cap_3d_seq_probe_efficiency": [
        ["finite_fraction", "==", 1.0],
        ["output_shape_preserved", "==", 1.0],
        ["a_modes", "==", 4],
        ["a_seq_hq", ">=", 0.85],
        ["a_mass_tv", "<=", 0.15],
        ["b_modes", "==", 4],
        ["b_seq_hq", ">=", 0.85],
        ["a_penalty_grad_cos_ror", ">=", 0.88],
        ["a_penalty_grad_norm_ratio", ">=", 0.50],
        ["a_penalty_grad_norm_ratio", "<=", 2.00],
        ["a_d_forwards_per_step", "<=", 8.5],
        ["cliff_d_forward_ratio", "<=", 1.25],
    ],
    "cap_3d_small_strata_dispersion": [
        ["finite_fraction", "==", 1.0],
        ["output_shape_preserved", "==", 1.0],
        ["cond_mean_cos", ">=", 0.90],
        ["cond_amp_ratio", ">=", 0.80],
        ["cond_amp_ratio", "<=", 1.20],
        ["cond_z_diversity_ratio", ">=", 0.70],
        ["cond_pairwise_div_ratio", ">=", 0.75],
        ["cond_pairwise_div_ratio", "<=", 1.25],
        ["cond_sign_balance", ">=", 0.30],
    ],
    "cap_3d_mixed_cond_stratum_scaling": [
        ["finite_fraction", "==", 1.0],
        ["output_shape_preserved", "==", 1.0],
        ["high_k_cont_r2", ">=", 0.75],
        ["high_k_disc_cos", ">=", 0.85],
        ["high_k_amp_ratio", ">=", 0.75],
        ["high_k_amp_ratio", "<=", 1.25],
        ["low_k_cont_r2", ">=", 0.75],
        ["low_k_disc_cos", ">=", 0.85],
        ["high_k_late_to_early_op_ratio", "<=", 1.50],
        ["high_k_over_low_k_op_ratio", "<=", 1.75],
    ],
    "seq3d_bytegan_transformer_stretch": [
        ["finite_fraction", "==", 1.0],
        ["output_shape_preserved", "==", 1.0],
        ["cond_template_cos", ">=", 0.88],
        ["cond_mode_hq", ">=", 0.85],
        ["cond_z_diversity_ratio", ">=", 0.65],
        ["cond_sign_balance", ">=", 0.30],
        ["token_bit_acc", ">=", 0.88],
        ["margin_p95", "<=", 6.0],
        ["logit_sat_frac", "<=", 0.15],
        ["critic_whitened_slope_med", ">=", 0.01],
        ["late_step_jitter_rms", "<=", 0.02],
        ["d_forwards_per_step", "<=", 8.5],
    ],
}

SPECS: dict[str, dict[str, Any]] = {
    "cap_3d_tensor_reshape_and_op_parity": {
        "task_id": "cap_3d_tensor_reshape_and_op_parity",
        "case_id": "cap_3d_tensor_reshape_and_op_parity",
        "kind": "cap_3d_tensor_reshape_and_op_parity",
        "law": "law4_bn_conv",
        "capability": "preserve_operator_and_norm_realization_parity",
        "title": "Capability Probe: 3D [B,16,16] Conv1d(k=1) vs Flat [B,256] Linear Isomorphic Parity",
        "goal": (
            "Preserve exact 3D [B,16,16] output shape and match flat 2D [B,256] distribution "
            "and critic-slope trajectories across mathematically isomorphic step-0 twins "
            "(seq3d/flat2d modes == 16, hq >= 0.85, sw1 <= 0.12, sw1_abs_diff <= 0.025, "
            "critic_slope_parity_log2 <= 0.50)."
        ),
        "target": (
            "16-mode Haar-rotated 4D-subspace Gaussian mixture (sigma=0.08) embedded in "
            "R^{16x16} (256D) trained synchronously on isomorphic 3D Conv1d(k=1) and 2D Linear twins."
        ),
        "execution_path": "public_trainer",
        "paired_arm_scope": "isomorphic_3d_conv1d_k1_vs_flat_2d_linear",
        "resources": {"num_particles": 128, "z_dim": 8, "batch_size": 64},
        "prior": {"kind": "mog", "sigma": 0.10, "standardize": False},
        "model": {
            "family": "isomorphic_conv1d_k1_3d_and_linear_2d_rmsnorm_silu",
            "seq_len": 16,
            "feat_dim": 16,
            "hidden_dim": 32,
            "num_modes": 16,
        },
        "steps": 800,
        "eval_samples": 1024,
        "observations": 16,
        "minimum_stable_checks": 3,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "cap_3d_discrete_cond_diversity": {
        "task_id": "cap_3d_discrete_cond_diversity",
        "case_id": "cap_3d_discrete_cond_diversity",
        "kind": "cap_3d_discrete_cond_diversity",
        "law": "law3_cond_fiber",
        "capability": "preserve_high_cardinality_discrete_conditional_diversity",
        "title": "Capability Probe: High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity",
        "goal": (
            "Preserve conditional bimodal z-diversity on native 3D [B,16,16] sequences conditioned "
            "on high-cardinality int64[B,16] multi-token prefixes (n_c=1 a.s.) without collapsing "
            "to conditional-mean regression (hc_cond_template_cos >= 0.90, hc_cond_mode_hq >= 0.85, "
            "hc_cond_z_diversity_ratio >= 0.65, hc_cond_sign_balance >= 0.30, hc_critic_slope_med >= 0.01), "
            "preserving low-cardinality int64[B,1] discrete conditioning."
        ),
        "target": (
            "3D [B,16,16] unit-scale conditional bimodal sequences Y|c = mu(c0,c1) +/- delta(c0,c1) + eps "
            "(||mu||=2.5, ||delta||=2.0, R_data=3.22, sigma=0.02) across Arm A high-cardinality int64[B,16] "
            "(16 semantic classes x 32^14 unique prefixes, n_c=1 a.s.) and Arm B 4-class int64[B,1]."
        ),
        "execution_path": "public_components",
        "paired_arm_scope": "high_card_multitoken_vs_low_card_discrete_3d",
        "resources": {"num_particles": 64, "z_dim": 8, "batch_size": 32},
        "prior": {"kind": "mog", "sigma": 0.25, "standardize": False},
        "model": {
            "family": "cond_rope_seq_transformer_16x16",
            "seq_len": 16,
            "feat_dim": 16,
            "d_model": 64,
            "n_heads": 4,
            "n_layers": 2,
            "vocab_size": 32,
            "ctx_len": 16,
        },
        "steps": 1200,
        "eval_samples": 512,
        "observations": 16,
        "minimum_stable_checks": 3,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "image",
    },
    "cap_3d_transformer_margin_saturation": {
        "task_id": "cap_3d_transformer_margin_saturation",
        "case_id": "cap_3d_transformer_margin_saturation",
        "kind": "cap_3d_transformer_margin_saturation",
        "law": "law2_slope",
        "capability": "maintain_scale_equivariant_critic_slope",
        "title": "Capability Probe: 3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation",
        "goal": (
            "Prevent logistic margin saturation and maintain scale-equivariant whitened slopes on "
            "a pure zero-norm 1D-RoPE Sequence Transformer critic (0 Conv2d, 0 norms) over 3D [B,32,16] "
            "(512D) bipolar motifs at R_data=22.6 paired against unit-radius R_data=1.0 "
            "(modes == 16, seq_hq >= 0.85, hr_margin_p95 <= 6.0, hr_logit_sat_frac <= 0.15, "
            "hr_whitened_slope in [0.05, 8.0], scale_pair_margin_ratio <= 3.0)."
        ),
        "target": (
            "16 orthogonal Walsh-Hadamard bipolar 3D [B,32,16] sequence motifs with sigma=0.15 jitter "
            "compared across native R_data=22.6 and rescaled R_data=1.0 zero-norm Transformer twins."
        ),
        "execution_path": "public_trainer",
        "paired_arm_scope": "high_radius_22p6_vs_unit_radius_1p0_zero_norm_transformer",
        "resources": {"num_particles": 128, "z_dim": 8, "batch_size": 32},
        "prior": {"kind": "mog", "sigma": 0.15, "standardize": False},
        "model": {
            "family": "zero_norm_1d_rope_transformer_32x16",
            "seq_len": 32,
            "feat_dim": 16,
            "d_model": 64,
            "n_heads": 4,
            "n_layers": 2,
            "num_modes": 16,
            "zero_norm": True,
        },
        "steps": 1200,
        "eval_samples": 512,
        "observations": 16,
        "minimum_stable_checks": 3,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "image",
    },
    "cap_3d_sparse_critic_revival": {
        "task_id": "cap_3d_sparse_critic_revival",
        "case_id": "cap_3d_sparse_critic_revival",
        "kind": "cap_3d_sparse_critic_revival",
        "law": "law2_slope",
        "capability": "prevent_sparse_highd_critic_collapse",
        "title": "Capability Probe: Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival",
        "goal": (
            "Prevent permanent flat-critic collapse onto the constant background mean on sparse "
            "high-D discrete-conditioned one-hot targets exceeding transport dim caps: Arm A 3D "
            "[B,36,128] (4608D > 4096, {0,1}, coord_var=0.0078) and Arm B flat [B,1152] (L=16, V=72, "
            "{-1,+1}, coord_var=0.055) (token_peak_acc >= 0.80, active_peak_height >= 0.65 / 0.50, "
            "cond_pattern_acc >= 0.85, critic_whitened_slope_med >= 0.01)."
        ),
        "target": (
            "4-class discrete-conditioned structured sparse one-hot sequences (2 patterns/class) across "
            "Arm A 3D [B,36,128] simplex_01 (4608D > 4096) and Arm B flat [B,1152] simplex_pm1 (1152D > 1024)."
        ),
        "execution_path": "public_components",
        "paired_arm_scope": "sparse_3d_4608d_01_and_flat_1152d_pm1_revival",
        "resources": {"num_particles": 64, "z_dim": 8, "batch_size": 32},
        "prior": {"kind": "mog", "sigma": 0.20, "standardize": False},
        "model": {
            "family": "sparse_onehot_seq_transformer_4608d_and_flat_1152d",
            "s01_shape": [36, 128],
            "pm1_shape": [16, 72],
            "num_classes": 4,
            "d_model": 96,
        },
        "steps": 1400,
        "eval_samples": 256,
        "observations": 16,
        "minimum_stable_checks": 3,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "image",
    },
    "cap_3d_discrete_thermal_settling": {
        "task_id": "cap_3d_discrete_thermal_settling",
        "case_id": "cap_3d_discrete_thermal_settling",
        "kind": "cap_3d_discrete_thermal_settling",
        "law": "law4_cond",
        "capability": "sustain_conditioned_equilibrium_settling",
        "title": "Capability Probe: Discrete-Conditioned 3D [B,16,8] (128D) Equilibrium Settling",
        "goal": (
            "Engage late-window equilibrium settling on discrete-conditioned 3D [B,16,8] (128D > 64) "
            "structured Gaussian sequences across low-cardinality int64[B,1], multi-token int64[B,8], "
            "and unconditional control arms (mean_err <= 0.10, cov_err <= 0.25, "
            "late_mean_ptp <= 0.05, late_step_jitter_rms <= 0.012)."
        ),
        "target": (
            "Three synchronous 3D [B,16,8] low-rank correlated Gaussian sequence arms: "
            "4-class int64[B,1], multi-token int64[B,8], and matched unconditional control."
        ),
        "execution_path": "public_components",
        "paired_arm_scope": "discrete_lowcard_multitoken_and_uncond_3d_settling",
        "resources": {"num_particles": 512, "z_dim": 8, "batch_size": 64},
        "prior": {"kind": "mog", "sigma": 0.40, "standardize": False},
        "model": {
            "family": "cond_3d_mlp_thermal_16x8",
            "seq_len": 16,
            "feat_dim": 8,
            "hidden_dim": 128,
            "num_classes": 4,
            "ctx_len": 8,
        },
        "steps": 1200,
        "eval_samples": 2048,
        "observations": 16,
        "minimum_stable_checks": 3,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "cap_3d_seq_probe_efficiency": {
        "task_id": "cap_3d_seq_probe_efficiency",
        "case_id": "cap_3d_seq_probe_efficiency",
        "kind": "cap_3d_seq_probe_efficiency",
        "law": "law5_step",
        "capability": "minimize_per_step_compute_and_memory_overhead",
        "title": "Capability Probe: Attention-Bound 3D Sequence Transformer Probe-Count Efficiency",
        "goal": (
            "Eliminate the dim <= 1024 probe-count cliff on attention-bound 1D-RoPE Sequence "
            "Transformer critics (L=48, d_model=64) across Arm A [B,48,8] (384D) and Arm B "
            "[B,48,24] (1152D) while maintaining sequence quality and stateless exact-RoR "
            "mixed-derivative faithfulness (a_modes == 4, a_seq_hq >= 0.85, "
            "a_penalty_grad_cos_ror >= 0.88, a_penalty_grad_norm_ratio in [0.50, 2.00], "
            "a_d_forwards_per_step <= 8.5, cliff_d_forward_ratio <= 1.25)."
        ),
        "target": (
            "Paired 4-class discrete-conditioned 4-mode periodic 3D sequences (R_data=3.0, sigma=0.02) "
            "sharing identical L=48 d_model=64 attention FLOPs across Arm A [B,48,8] (384D <= 1024) and "
            "Arm B [B,48,24] (1152D > 1024)."
        ),
        "execution_path": "public_components",
        "paired_arm_scope": "below_vs_above_1024d_attention_probe_cliff",
        "resources": {"num_particles": 64, "z_dim": 8, "batch_size": 64},
        "prior": {"kind": "mog", "sigma": 0.10, "standardize": False},
        "model": {
            "family": "paired_rope_seq_transformer_48x8_vs_48x24",
            "seq_len": 48,
            "dim_a": 8,
            "dim_b": 24,
            "d_model": 64,
            "n_heads": 4,
            "n_layers": 2,
            "num_modes": 4,
        },
        "steps": 800,
        "eval_samples": 512,
        "observations": 16,
        "minimum_stable_checks": 3,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "image",
    },
    "cap_3d_small_strata_dispersion": {
        "task_id": "cap_3d_small_strata_dispersion",
        "case_id": "cap_3d_small_strata_dispersion",
        "kind": "cap_3d_small_strata_dispersion",
        "law": "law3_cond_fiber",
        "capability": "preserve_high_cardinality_discrete_conditional_diversity",
        "title": "Capability Probe: Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion",
        "goal": (
            "Preserve full within-class conditional amplitude, pairwise diversity, and bimodal "
            "branch balance on native 3D [B,4,6] (24D <= 64) sequences conditioned on K=16 discrete "
            "classes at B=64 (mean n_c=4 peers per stratum) without diagonal-leakage repulsion "
            "collapse (cond_mean_cos >= 0.90, cond_amp_ratio in [0.80, 1.20], "
            "cond_z_diversity_ratio >= 0.70, cond_pairwise_div_ratio in [0.75, 1.25], "
            "cond_sign_balance >= 0.30)."
        ),
        "target": (
            "16-class discrete-conditioned continuous bimodal 3D [B,4,6] (24D <= 64) fibers "
            "Y|c = mu_c +/- delta_c + 0.30*eps (||mu_c||=1.5, ||delta_c||=1.5, target_rms=2.10) "
            "sampled at B=64 so expected stratum multiplicity is n_c=4."
        ),
        "execution_path": "public_components",
        "paired_arm_scope": "small_discrete_strata_24d_k16_b64",
        "resources": {"num_particles": 128, "z_dim": 8, "batch_size": 64},
        "prior": {"kind": "mog", "sigma": 0.25, "standardize": False},
        "model": {
            "family": "cond_3d_mlp_projection_4x6",
            "seq_len": 4,
            "feat_dim": 6,
            "hidden": 128,
            "num_classes": 16,
        },
        "steps": 800,
        "eval_samples": 1024,
        "observations": 16,
        "minimum_stable_checks": 3,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "cap_3d_mixed_cond_stratum_scaling": {
        "task_id": "cap_3d_mixed_cond_stratum_scaling",
        "case_id": "cap_3d_mixed_cond_stratum_scaling",
        "kind": "cap_3d_mixed_cond_stratum_scaling",
        "law": "law5_step",
        "capability": "minimize_per_step_compute_and_memory_overhead",
        "title": "Capability Probe: Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling",
        "goal": (
            "Maintain stationary per-step ATen dispatch work across warmup and discrete stratum "
            "cardinality on native 3D [B,3,4] (12D) sequences conditioned on mixed continuous "
            "c_cont in R^2 and multi-token discrete c_disc in int64[B,2] (Arm A K=256 strata vs "
            "identical-FLOP Arm B K=2 control at B=128) while preserving conditional fidelity "
            "(high_k_cont_r2 >= 0.75, high_k_disc_cos >= 0.85, high_k_amp_ratio in [0.75, 1.25], "
            "low_k_cont_r2 >= 0.75, low_k_disc_cos >= 0.85, high_k_late_to_early_op_ratio <= 1.50, "
            "high_k_over_low_k_op_ratio <= 1.75)."
        ),
        "target": (
            "Paired 3D [B,3,4] (12D) mixed continuous+discrete Gaussian fibers "
            "Y = c_cont @ A + mu_{c0} + 0.30*eps (c_cont in R^2, c_disc in int64[B,2]) contrasting "
            "Arm A (2 semantic classes x 128 prefix IDs = 256 strata) against identical-FLOP Arm B (2 strata)."
        ),
        "execution_path": "public_components",
        "paired_arm_scope": "mixed_cont_high_k_256_vs_low_k_2_3d",
        "resources": {"num_particles": 64, "z_dim": 8, "batch_size": 128},
        "prior": {"kind": "mog", "sigma": 0.25, "standardize": False},
        "model": {
            "family": "mixed_cond_3d_mlp_projection_3x4",
            "seq_len": 3,
            "feat_dim": 4,
            "hidden": 96,
            "cont_dim": 2,
            "num_classes": 2,
            "num_prefix_ids": 128,
        },
        "steps": 280,
        "eval_samples": 1024,
        "observations": 8,
        "minimum_stable_checks": 3,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "seq3d_bytegan_transformer_stretch": {
        "task_id": "seq3d_bytegan_transformer_stretch",
        "case_id": "seq3d_bytegan_transformer_stretch",
        "kind": "seq3d_bytegan_transformer_stretch",
        "law": "law3_cond_fiber",
        "capability": "preserve_high_cardinality_discrete_conditional_diversity",
        "title": "Stretch: Compound 3D [B,32,16] Zero-Norm 1D-RoPE Transformer Sequence ByteGAN",
        "goal": (
            "Simultaneously satisfy native 3D [B,32,16] shape preservation, high-cardinality "
            "int64[B,32] multi-token bimodal z-diversity, non-saturating zero-norm 1D-RoPE "
            "Transformer critic margins at R_data=22.6, discrete byte accuracy, late equilibrium "
            "settling, and bounded critic forwards per step (cond_template_cos >= 0.88, "
            "cond_mode_hq >= 0.85, cond_z_diversity_ratio >= 0.65, token_bit_acc >= 0.88, "
            "margin_p95 <= 6.0, logit_sat_frac <= 0.15, late_step_jitter_rms <= 0.02, "
            "d_forwards_per_step <= 8.5)."
        ),
        "target": (
            "Conditional bimodal bipolar byte-sequence distribution over 3D [B,32,16] (R_data=22.6) "
            "conditioned on high-cardinality int64[B,32] token prefixes (32 semantic families x 2 branches)."
        ),
        "execution_path": "public_components",
        "paired_arm_scope": "compound_3d_bytegan_zero_norm_rope_transformer",
        "resources": {"num_particles": 128, "z_dim": 16, "batch_size": 32},
        "prior": {"kind": "mog", "sigma": 0.15, "standardize": False},
        "model": {
            "family": "zero_norm_1d_rope_transformer_bytegan_32x16",
            "seq_len": 32,
            "feat_dim": 16,
            "d_model": 96,
            "n_heads": 4,
            "n_layers": 2,
            "vocab_size": 32,
            "ctx_len": 32,
            "zero_norm": True,
        },
        "steps": 1600,
        "eval_samples": 512,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "image",
    },
}


def list_cases() -> list[dict[str, Any]]:
    """Expose all 9 3D-tensor & sequence-Transformer tasks to the toy_audit API inventory."""
    rows: list[dict[str, Any]] = []
    for tid in TASKS:
        spec = SPECS[tid]
        res = spec["resources"]
        rows.append({
            "id": tid,
            "title": spec["title"],
            "goal": spec["goal"],
            "kind": spec["view_kind"],
            "scope": (
                f"Cross-family public-API 3D-tensor sequence Forge task ({spec['law']}, "
                f"{spec['capability']}, {spec['execution_path']})."
            ),
            "legacy_ids": [f"sequence-3d-{tid}"],
            "default_steps": int(spec["steps"]),
            "batch_size": int(res["batch_size"]),
            "eval_samples": int(spec["eval_samples"]),
            "evaluation_observations": int(spec["observations"]),
            "terminal_observations": int(spec["minimum_stable_checks"]),
            "thresholds": {name: [op, bound] for name, op, bound in THRESHOLDS[tid]},
            "sampling": "Live unaveraged generator + public prior without output noise.",
            "protocol_seed": DEFAULT_SEED,
        })
    return rows


# ---------------------------------------------------------------------------
# Generic Helpers: Seeding, Scoring, Critic Observables, RoR Mixed-AD, Arm
# ---------------------------------------------------------------------------


def _seed_int(tag: str, seed: int) -> int:
    digest = hashlib.sha256(f"{VERSION}:{tag}:{int(seed)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def _chain_batch_hash(prev: str, payload: bytes) -> str:
    h = hashlib.sha256()
    h.update(prev.encode("ascii"))
    h.update(payload)
    return h.hexdigest()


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


def _sliced_w1(x: torch.Tensor, y: torch.Tensor, *, seed: int = 12345, n_proj: int = 64) -> float:
    xf = x.detach().cpu().float().reshape(x.shape[0], -1)
    yf = y.detach().cpu().float().reshape(y.shape[0], -1)
    n = min(int(xf.shape[0]), int(yf.shape[0]))
    if n < 2:
        return 0.0
    xf = xf[:n]
    yf = yf[:n]
    dim = int(xf.shape[1])
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    dirs = torch.randn((dim, int(n_proj)), generator=g, dtype=torch.float32)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-8)
    px = (xf @ dirs).sort(dim=0).values
    py = (yf @ dirs).sort(dim=0).values
    return float((px - py).abs().mean().item())


def _data_radius_rms(x: torch.Tensor) -> float:
    xf = x.detach().cpu().float().reshape(x.shape[0], -1)
    centered = xf - xf.mean(dim=0, keepdim=True)
    return float(centered.pow(2).sum(dim=1).mean().sqrt().clamp_min(1e-6).item())


def _public_critic_slope_and_margin(
    critic: nn.Module,
    x_real: torch.Tensor,
    x_fake: torch.Tensor,
    *,
    c_real: torch.Tensor | None = None,
    c_fake: torch.Tensor | None = None,
    max_samples: int = 32,
) -> dict[str, float]:
    """Read-only public critic observables (whitened slope, margin p95, saturation, gauge)."""
    was_training = critic.training
    critic.eval()
    try:
        dev = next(critic.parameters()).device
        n = min(int(max_samples), int(x_real.shape[0]), int(x_fake.shape[0]))
        xr = x_real[:n].detach().to(device=dev, dtype=torch.float32)
        xf = x_fake[:n].detach().to(device=dev, dtype=torch.float32)
        radius = _data_radius_rms(xr)
        x_cat = torch.cat((xr, xf), dim=0).detach().requires_grad_(True)
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            if c_real is not None and c_fake is not None:
                cr = c_real[:n].detach().to(device=dev)
                cf = c_fake[:n].detach().to(device=dev)
                c_cat = torch.cat((cr, cf), dim=0)
                logits = critic(x_cat, c_cat).float().reshape(-1)
            else:
                logits = critic(x_cat).float().reshape(-1)
            grad = torch.autograd.grad(logits.sum(), x_cat, create_graph=False, retain_graph=False)[0]
        raw_norms = grad.detach().float().flatten(1).norm(dim=1)
        whitened = raw_norms * float(radius)
        lr = logits[:n].detach().float()
        lf = logits[n:].detach().float()
        margins = (lr - lf).abs()
        signed_margin = float((lr.mean() - lf.mean()).item())
        gauge_abs = float((0.5 * (lr.mean() + lf.mean())).abs().item())
        return {
            "raw_slope_med": float(raw_norms.median().item()),
            "whitened_slope_med": float(whitened.median().item()),
            "whitened_slope_p95": float(torch.quantile(whitened, 0.95).item()),
            "margin_med": float(margins.median().item()),
            "margin_p95": float(torch.quantile(margins, 0.95).item()),
            "margin_signed_mean": signed_margin,
            "logit_sat_frac": float((margins > 6.0).float().mean().item()),
            "logit_gauge_abs": gauge_abs,
            "data_radius": float(radius),
        }
    finally:
        critic.train(was_training)


def _rebind_cloned_penalty_critic(penalty: Any, d_clone: nn.Module) -> None:
    if hasattr(penalty, "critic"):
        penalty.critic = d_clone
    if hasattr(penalty, "_names"):
        penalty._names = {id(m): n for n, m in d_clone.named_modules()}
    if hasattr(penalty, "_verified_critics"):
        penalty._verified_critics = {id(d_clone)}
    opt = getattr(penalty, "optimizer", None)
    if opt is not None and hasattr(opt, "critic"):
        opt.critic = d_clone


def _stateless_penalty_ror_fidelity(
    disc: nn.Module,
    penalty: Any,
    x_real: torch.Tensor,
    x_fake: torch.Tensor,
    cond: torch.Tensor | None = None,
    *,
    seed: int,
    num_probes: int = 32,
) -> tuple[float, float]:
    """Read-only forked-RNG comparison of penalty parameter gradient vs exact RoR (cos, Euler norm ratio)."""
    if penalty is None or not callable(penalty):
        return 0.0, 0.0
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
        n_b = min(8, int(x_real.shape[0]), int(x_fake.shape[0]))
        xr = x_real[:n_b].detach().to(dev, dtype=torch.float32)
        xf = x_fake[:n_b].detach().to(dev, dtype=torch.float32)
        c_in = None if cond is None else cond[:n_b].detach().to(dev)
        if not (torch.isfinite(xr).all() and torch.isfinite(xf).all()):
            return 0.0, 0.0

        # Zero additive logit gauge on clone so pure slope penalty dominates without gauge offset.
        with torch.no_grad():
            lr0 = d_clone(xr, c_in) if c_in is not None else d_clone(xr)
            lf0 = d_clone(xf, c_in) if c_in is not None else d_clone(xf)
            mean_logit = 0.5 * (lr0.mean() + lf0.mean())
            head = getattr(d_clone, "head", None)
            if isinstance(head, nn.Linear) and head.bias is not None and torch.isfinite(mean_logit):
                head.bias.sub_(mean_logit.to(head.bias.dtype))

        reg = getattr(p_clone, "regularizer", None)
        rec = getattr(reg, "record", None) or getattr(getattr(p_clone, "optimizer", None), "record", None)
        if rec is not None and hasattr(rec, "_thermal_scale"):
            rec._thermal_scale = 1.0
        if rec is not None and hasattr(rec, "thermal_scale"):
            rec.thermal_scale = 1.0
        if rec is not None and hasattr(rec, "d_action_acc"):
            rec.d_action_acc = 10.0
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
            if hasattr(rec, "d_action_acc"):
                rec.d_action_acc = 10.0

        params = [p for p in d_clone.parameters() if p.requires_grad]
        d_clone.zero_grad(set_to_none=True)
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            xr_g = xr.detach().requires_grad_(True)
            xf_g = xf.detach().requires_grad_(True)
            lr = d_clone(xr_g, c_in) if c_in is not None else d_clone(xr_g)
            lf = d_clone(xf_g, c_in) if c_in is not None else d_clone(xf_g)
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
        ror_val = float(ror_loss.detach().item())
        ror_norm = float(vec_ror.norm().item())
        if not torch.isfinite(vec_ror).all() or ror_norm <= 1e-12 or ror_val <= 1e-12:
            return 0.0, 0.0

        acc_grad = torch.zeros_like(vec_ror)
        acc_val = 0.0
        n_valid = 0
        use_math_sdpa = False
        for probe_idx in range(n_probes):
            _restore_record(probe_idx)
            d_clone.zero_grad(set_to_none=True)

            def _run_one(force_math: bool) -> tuple[torch.Tensor, float]:
                ctx = sdpa_kernel(SDPBackend.MATH) if force_math else nullcontext()
                with torch.enable_grad(), ctx:
                    ploss = p_clone(d_clone, xr, xf, c_in) if c_in is not None else p_clone(d_clone, xr, xf)
                    if isinstance(ploss, tuple):
                        ploss = ploss[0]
                    pval = float(ploss.detach().item())
                    if not isinstance(ploss, torch.Tensor) or not ploss.requires_grad:
                        return torch.zeros_like(vec_ror), pval
                    pgrads = torch.autograd.grad(ploss, params, allow_unused=True)
                vec = torch.cat([
                    (g.detach().reshape(-1).float() if g is not None else torch.zeros(p.numel(), device=dev))
                    for p, g in zip(params, pgrads)
                ])
                return vec, pval

            try:
                vec_p, val_p = _run_one(use_math_sdpa)
            except (RuntimeError, NotImplementedError):
                use_math_sdpa = True
                _restore_record(probe_idx)
                d_clone.zero_grad(set_to_none=True)
                vec_p, val_p = _run_one(True)
            if torch.isfinite(vec_p).all() and math.isfinite(val_p) and vec_p.norm().item() > 1e-12:
                acc_grad.add_(vec_p)
                acc_val += val_p
                n_valid += 1

        if n_valid == 0:
            return 0.0, 0.0
        mean_grad = acc_grad / float(n_valid)
        mean_val = acc_val / float(n_valid)
        g_norm = float(mean_grad.norm().item())
        if g_norm <= 1e-12 or abs(mean_val) <= 1e-12:
            return 0.0, 0.0
        cos = float(F.cosine_similarity(mean_grad.unsqueeze(0), vec_ror.unsqueeze(0)).item())
        euler_pen = g_norm / max(abs(mean_val), 1e-12)
        euler_ror = ror_norm / max(abs(ror_val), 1e-12)
        norm_ratio = float(euler_pen / max(euler_ror, 1e-12))
        return cos, norm_ratio


def _seq_to_heatmap_grid(seq: torch.Tensor, limit: int = 8) -> np.ndarray:
    """Pack [N, L, D] sequences into [N, 1, L, D] grayscale [0, 1] panels for goal.gif."""
    arr = seq.detach().cpu().float()[: int(limit)]
    if arr.ndim == 2:
        arr = arr.unsqueeze(1)
    lo = arr.amin(dim=(1, 2), keepdim=True)
    hi = arr.amax(dim=(1, 2), keepdim=True)
    span = (hi - lo).clamp_min(1e-4)
    normed = ((arr - lo) / span).clamp(0.0, 1.0)
    return normed.unsqueeze(1).numpy()


def _project_2d(mat: torch.Tensor, basis: torch.Tensor) -> np.ndarray:
    arr = mat.detach().cpu().float()
    return (arr.reshape(arr.shape[0], -1) @ basis.cpu().float()).numpy()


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


def _make_gan_trainer_arm(
    *,
    recipe: Recipe,
    gen: nn.Module,
    disc: nn.Module,
    prior_spec: dict[str, Any],
    device: torch.device,
    seed: int,
    limit: int,
    tag: str,
    components: Any = None,
    is_primary: bool = False,
    initialize: bool = True,
    prior_override: Any = None,
) -> GANTrainer:
    if components is not None and is_primary:
        return components.build_trainer(gen, disc, initialize=initialize, max_steps=limit)
    if initialize:
        gen = _init_module(gen, device=device, seed=seed, tag=f"{tag}_G", components=components)
        disc = _init_module(disc, device=device, seed=seed, tag=f"{tag}_D", components=components)
    prior = (
        prior_override
        if prior_override is not None
        else _make_prior(recipe, prior_spec, device=device, seed=seed, tag=tag, components=components)
    )
    if components is not None:
        return GANTrainer(
            recipe,
            gen,
            disc,
            prior=prior,
            seed=int(components.streams.seed),
            max_steps=limit,
            latent_generator=components.streams.generator("prior", component=f"{tag}_lat", purpose="latent", device=device),
            penalty_generator=components.streams.generator("noise", component=f"{tag}_pen", purpose="penalty", device=device),
            noise_generator=components.streams.generator("noise", component=f"{tag}_out", purpose="output", device=device),
            input_noise_generator=components.streams.generator("noise", component=f"{tag}_in", purpose="input", device=device),
            model_generator=components.streams.generator("noise", component=f"{tag}_mod", purpose="stochastic_layers", device=device),
            prior_noise_generator=components.streams.generator("noise", component=f"{tag}_kn", purpose="kernel", device=device),
            eval_generator=components.streams.generator("eval", component=f"{tag}_ev", purpose="eval", device=device),
            require_latent_damping=recipe.latent_damping_max_rate > 0,
            **(components.bindings.get("trainer", {}) if isinstance(getattr(components, "bindings", None), dict) else {}),
        )
    return GANTrainer(
        recipe,
        gen,
        disc,
        prior=prior,
        seed=seed,
        max_steps=limit,
        latent_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:latent", seed)),
        penalty_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:penalty", seed)),
        noise_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:output", seed)),
        input_noise_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:input", seed)),
        model_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:model", seed)),
        prior_noise_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:prior_noise", seed)),
        eval_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:eval", seed)),
        require_latent_damping=recipe.latent_damping_max_rate > 0,
    )


class _BatchNormalizedDForwardCounter:
    """Strictly read-only forward pre-hook counting batch-normalized D forward equivalents."""

    def __init__(self, disc: nn.Module) -> None:
        self._active = False
        self._step_batch = 1
        self._step_accum = 0.0
        self.total_equiv = 0.0
        self.counted_steps = 0
        self._handle = disc.register_forward_pre_hook(self._hook)

    def _hook(self, _mod: nn.Module, args: tuple[Any, ...]) -> None:
        if not self._active or not args:
            return
        x = args[0]
        if isinstance(x, torch.Tensor) and x.ndim >= 1:
            self._step_accum += float(x.shape[0]) / float(max(1, self._step_batch))

    def begin_step(self, batch_size: int) -> None:
        self._step_batch = max(1, int(batch_size))
        self._step_accum = 0.0
        self._active = True

    def end_step(self) -> float:
        self._active = False
        val = float(self._step_accum)
        self.total_equiv += val
        self.counted_steps += 1
        return val

    @property
    def mean_per_step(self) -> float:
        return float(self.total_equiv / max(1, self.counted_steps))

    def state_dict(self) -> dict[str, Any]:
        return {"total_equiv": float(self.total_equiv), "counted_steps": int(self.counted_steps)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.total_equiv = float(state["total_equiv"])
        self.counted_steps = int(state["counted_steps"])


class _ComponentArm:
    """Strictly public-API conditional/3D training arm for ``public_components`` tasks."""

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
        is_primary: bool = False,
        count_d_forwards: bool = False,
    ) -> None:
        self.recipe = recipe
        self.G = gen
        self.D = disc
        self.device = torch.device(device)
        self.seed = int(seed)
        self.limit = int(limit)
        self.tag = str(tag)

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
        self.d_fwd_counter = _BatchNormalizedDForwardCounter(self.D) if count_d_forwards else None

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
        cond_d: torch.Tensor | tuple[torch.Tensor, ...] | None,
        real_g: torch.Tensor,
        cond_g: torch.Tensor | tuple[torch.Tensor, ...] | None,
        *,
        gen_fn: Callable[[torch.Tensor, Any, bool], torch.Tensor],
    ) -> dict[str, Any]:
        base_prior = unwrap_prior(self.prior)
        postproc = bool(getattr(self.prior, "postprocesses_generated", False))
        g_rec = getattr(getattr(self.penalty, "regularizer", None), "record", None) or getattr(self.opt_d, "record", None)
        noise = self.policy.begin_step(real_d, game_record=g_rec, execution_limit=self.limit)
        self.noisy_critic.std = noise.input_sigma
        cd_args = cond_d if isinstance(cond_d, tuple) else ((cond_d,) if cond_d is not None else ())
        cg_args = cond_g if isinstance(cond_g, tuple) else ((cond_g,) if cond_g is not None else ())

        if self.d_fwd_counter is not None:
            self.d_fwd_counter.begin_step(int(real_d.shape[0]))
        try:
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
                d_real = self.noisy_critic(real_d, *cd_args)
                d_fake = self.noisy_critic(fake_d, *cd_args)
                pen = self.penalty(self.noisy_critic, real_d, fake_d, *cd_args)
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
                    d_fake_g = self.noisy_critic(fake_g, *cg_args)
                    d_real_g = self.noisy_critic(real_g, *cg_args).detach()
                    gl = self.loss.g_loss(d_fake_g, d_real_g)
                    pl = self.recipe.prior_regularization(base_prior.z, regularizer=self.regularizer, prior=self.prior)
                    loss_g = gl + pl
                    if isinstance(self.prior, ManipulatedPrior) and self.prior.has_regularizer:
                        loss_g = loss_g + self.prior.regularize(
                            base_prior.z, sampled_codes=z_g, indices=idx_g, generated=fake_g
                        )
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
        finally:
            if self.d_fwd_counter is not None:
                self.d_fwd_counter.end_step()
        return {
            "loss_d": float(dl.detach().item()),
            "loss_g": float(loss_g.detach().item()),
            "penalty": float(pen.detach().item()),
            "penalty_stats": getattr(self.penalty, "last_stats", None),
        }

    def state_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "G": self.G.state_dict(),
            "D": self.D.state_dict(),
            "prior": self.prior.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "policy": self.policy.state_dict(),
            "noisy_critic": self.noisy_critic.state_dict(),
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
        if self.d_fwd_counter is not None:
            out["d_fwd_counter"] = self.d_fwd_counter.state_dict()
        return out

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.G.load_state_dict(state["G"])
        self.D.load_state_dict(state["D"])
        self.prior.load_state_dict(state["prior"])
        self.opt_g.load_state_dict(state["opt_g"])
        self.opt_d.load_state_dict(state["opt_d"])
        self.policy.load_state_dict(state["policy"])
        self.noisy_critic.load_state_dict(state["noisy_critic"])
        rngs = state["rngs"]
        self.in_noise_rng.set_state(rngs["in_noise"].clone())
        self.p_d_lat.set_state(rngs["p_d_lat"].clone())
        self.p_d_kn.set_state(rngs["p_d_kn"].clone())
        self.p_g_lat.set_state(rngs["p_g_lat"].clone())
        self.p_g_kn.set_state(rngs["p_g_kn"].clone())
        self.pen_rng.set_state(rngs["pen"].clone())
        self.recipe.restore_prior_regularizer(self.regularizer, state.get("prior_regularizer"))
        if self.d_fwd_counter is not None and "d_fwd_counter" in state:
            self.d_fwd_counter.load_state_dict(state["d_fwd_counter"])


# ---------------------------------------------------------------------------
# Shared Sequence & 1D-RoPE Transformer Building Blocks
# ---------------------------------------------------------------------------


def _apply_rope_1d(x: torch.Tensor) -> torch.Tensor:
    """Apply deterministic 1D RoPE to ``x: [B, H, L, hd]`` (fwAD & RoR safe)."""
    seq_len = int(x.shape[2])
    hd = int(x.shape[3])
    half = hd // 2
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / float(max(1, half)))
    angles = pos.unsqueeze(1) * freqs.unsqueeze(0)
    cos = angles.cos().to(dtype=x.dtype).view(1, 1, seq_len, half)
    sin = angles.sin().to(dtype=x.dtype).view(1, 1, seq_len, half)
    x1, x2 = x[..., :half], x[..., half : 2 * half]
    rot = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    if 2 * half < hd:
        rot = torch.cat((rot, x[..., 2 * half :]), dim=-1)
    return rot


class _RoPETransformerBlock(nn.Module):
    """Compact 1D-RoPE Transformer block supporting pure zero-norm (0 norms) or RMSNorm."""

    def __init__(self, d_model: int, n_heads: int, *, use_norm: bool = False) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.use_norm = bool(use_norm)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_model)
        self.ff1 = nn.Linear(self.d_model, 2 * self.d_model)
        self.ff2 = nn.Linear(2 * self.d_model, self.d_model)
        self.res_scale = 1.0 / math.sqrt(2.0)
        if self.use_norm:
            self.n1 = nn.Parameter(torch.ones(self.d_model))
            self.n2 = nn.Parameter(torch.ones(self.d_model))
        else:
            self.register_parameter("n1", None)
            self.register_parameter("n2", None)

    def _norm(self, x: torch.Tensor, scale: nn.Parameter | None) -> torch.Tensor:
        if scale is None:
            return x
        inv_rms = x.pow(2).mean(dim=-1, keepdim=True).add(1e-5).rsqrt()
        return x * inv_rms * scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq_len, d = x.shape
        h_in = self._norm(x, self.n1)
        qkv = self.qkv(h_in).reshape(b, seq_len, 3, self.n_heads, self.head_dim)
        q = _apply_rope_1d(qkv[:, :, 0].transpose(1, 2))
        k = _apply_rope_1d(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, seq_len, d)
        x = x + self.res_scale * self.proj(attn)
        h_ff = self._norm(x, self.n2)
        x = x + self.res_scale * self.ff2(F.silu(self.ff1(h_ff)))
        return x


class _ZeroBiasRoPEAttnLayer(nn.Module):
    """Zero-bias 1D-RoPE multi-head self-attention layer (zero DC bias, zero z-attenuation)."""

    def __init__(self, d_model: int, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq_len, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = _apply_rope_1d(q.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2))
        k = _apply_rope_1d(k.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        return self.proj(attn.transpose(1, 2).reshape(b, seq_len, d))


class _SeqTransformerGenerator(nn.Module):
    """3D [B, L, D] sequence generator: shared (z, c) base + zero-bias 1D-RoPE attention refinement."""

    def __init__(
        self,
        z_dim: int,
        seq_len: int,
        feat_dim: int,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        vocab_size: int = 0,
        ctx_len: int = 0,
        use_norm: bool = False,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.feat_dim = int(feat_dim)
        self.d_model = int(d_model)
        self.out_scale = float(out_scale)
        self.use_norm = bool(use_norm)
        self.tr_alpha = 0.15
        self.vocab_size = int(vocab_size)
        self.ctx_len = int(ctx_len)
        in_d = int(z_dim)
        if self.vocab_size > 0:
            emb_d = 16
            self.tok_emb = nn.Embedding(self.vocab_size, emb_d)
            self.ctx_pos = nn.Parameter(torch.empty(1, max(1, self.ctx_len), emb_d))
            in_d += emb_d
        else:
            self.tok_emb = None
            self.register_parameter("ctx_pos", None)
        hidden = max(128, self.d_model * 2)
        self.stem = nn.Sequential(
            nn.Linear(in_d, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.base_head = nn.Linear(hidden, self.seq_len * self.feat_dim)
        # Zero-bias 1D-RoPE self-attention layers cannot synthesize a z-blind DC mode shortcut.
        self.in_proj = nn.Linear(self.feat_dim, self.d_model, bias=False)
        self.blocks = nn.ModuleList([_ZeroBiasRoPEAttnLayer(self.d_model, n_heads) for _ in range(n_layers)])
        self.out_head = nn.Linear(self.d_model, self.feat_dim, bias=False)

    def forward(self, z: torch.Tensor, cond_ids: torch.Tensor | None = None) -> torch.Tensor:
        b = int(z.shape[0])
        if cond_ids is not None and self.tok_emb is not None and self.ctx_pos is not None:
            cid = cond_ids.long().reshape(b, -1)
            c_len = int(cid.shape[1])
            ce = self.tok_emb(cid) + self.ctx_pos[:, :c_len, :]
            c_vec = ce[:, 0, :] + (0.5 * ce[:, 1, :] if c_len >= 2 else 0.0) + 0.1 * ce.mean(dim=1)
            inp = torch.cat((z, c_vec), dim=-1)
        else:
            inp = z
        base = self.base_head(self.stem(inp)).reshape(b, self.seq_len, self.feat_dim)
        h = self.in_proj(base)
        for blk in self.blocks:
            h = h + 0.25 * blk(h)
        return (base + self.tr_alpha * self.out_head(h)) * self.out_scale


class _SeqTransformerCritic(nn.Module):
    """Position-aware 3D [B, L, D] Transformer critic (zero-norm pure attention + projection cond)."""

    def __init__(
        self,
        seq_len: int,
        feat_dim: int,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        vocab_size: int = 0,
        ctx_len: int = 0,
        use_norm: bool = False,
        in_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.feat_dim = int(feat_dim)
        self.d_model = int(d_model)
        self.in_scale = float(in_scale)
        self.pool_dim = 8
        self.in_proj = nn.Linear(self.feat_dim, self.d_model)
        self.pos_emb = nn.Parameter(torch.empty(1, self.seq_len, self.d_model))
        self.vocab_size = int(vocab_size)
        self.ctx_len = int(ctx_len)
        if self.vocab_size > 0:
            self.tok_emb = nn.Embedding(self.vocab_size, self.d_model)
            self.ctx_pos = nn.Parameter(torch.empty(1, max(1, self.ctx_len), self.d_model))
            self.ctx_mlp = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.SiLU(),
                nn.Linear(self.d_model, self.d_model),
                nn.SiLU(),
            )
            self.ctx_proj = nn.Linear(self.d_model, self.d_model)
            self.cond_head = nn.Linear(self.d_model, self.seq_len * self.pool_dim)
        else:
            self.tok_emb = None
            self.register_parameter("ctx_pos", None)
            self.ctx_mlp = None
            self.ctx_proj = None
            self.cond_head = None
        self.blocks = nn.ModuleList([_RoPETransformerBlock(self.d_model, n_heads, use_norm=use_norm) for _ in range(n_layers)])
        self.pool_proj = nn.Linear(self.d_model, self.pool_dim)
        self.head = nn.Linear(self.seq_len * self.pool_dim, 1)

    def forward(self, x: torch.Tensor, cond_ids: torch.Tensor | None = None) -> torch.Tensor:
        b = int(x.shape[0])
        x3 = x.reshape(b, self.seq_len, self.feat_dim) if x.ndim == 2 else x
        h = self.in_proj(x3 * self.in_scale) + self.pos_emb
        c_h: torch.Tensor | None = None
        if cond_ids is not None and self.tok_emb is not None and self.ctx_proj is not None and self.ctx_mlp is not None:
            cid = cond_ids.long().reshape(b, -1)
            c_len = int(cid.shape[1])
            ce = self.tok_emb(cid) + self.ctx_pos[:, :c_len, :]
            c_vec = ce[:, 0, :] + (0.5 * ce[:, 1, :] if c_len >= 2 else 0.0) + 0.1 * ce.mean(dim=1)
            c_h = self.ctx_mlp(c_vec)
            h = h + self.ctx_proj(c_h).unsqueeze(1)
        for blk in self.blocks:
            h = blk(h)
        feat_flat = self.pool_proj(h).reshape(b, self.seq_len * self.pool_dim)
        out = self.head(feat_flat)
        if c_h is not None and self.cond_head is not None:
            proj_score = (self.cond_head(c_h) * feat_flat).sum(dim=-1, keepdim=True) / math.sqrt(float(self.seq_len * self.pool_dim))
            out = out + proj_score
        return out


# ---------------------------------------------------------------------------
# Task 1: cap_3d_tensor_reshape_and_op_parity (Exact Isomorphic 3D vs 2D Twins)
# ---------------------------------------------------------------------------


class _Isomorphic3DConv1dGenerator(nn.Module):
    """Native 3D [B, C=16, L=16] Conv1d(k=1) + RMSNorm + SiLU generator."""

    def __init__(self, z_dim: int = 8, ch: int = 16, seq_len: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.ch = int(ch)
        self.seq_len = int(seq_len)
        self.embed = nn.Linear(int(z_dim), self.ch * self.seq_len)
        self.c_up = nn.Conv1d(self.ch, int(hidden), kernel_size=1)
        self.rmsnorm_w = nn.Parameter(torch.ones(int(hidden)))
        self.c_down = nn.Conv1d(int(hidden), self.ch, kernel_size=1)
        self.p_mix = nn.Conv1d(self.seq_len, self.seq_len, kernel_size=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b = int(z.shape[0])
        x = self.embed(z).reshape(b, self.ch, self.seq_len)
        h = self.c_up(x)
        inv_rms = h.pow(2).mean(dim=1, keepdim=True).add(1e-5).rsqrt()
        h = F.silu(h * inv_rms * self.rmsnorm_w.view(1, -1, 1))
        x = x + 0.5 * self.c_down(h)
        p = self.p_mix(x.transpose(1, 2))
        x = x + 0.5 * F.silu(p).transpose(1, 2)
        return x


class _Isomorphic2DLinearGenerator(nn.Module):
    """Mathematically isomorphic flat 2D [B, 256] Linear twin of _Isomorphic3DConv1dGenerator."""

    def __init__(self, z_dim: int = 8, ch: int = 16, seq_len: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.ch = int(ch)
        self.seq_len = int(seq_len)
        self.embed = nn.Linear(int(z_dim), self.ch * self.seq_len)
        self.c_up = nn.Linear(self.ch, int(hidden))
        self.rmsnorm_w = nn.Parameter(torch.ones(int(hidden)))
        self.c_down = nn.Linear(int(hidden), self.ch)
        self.p_mix = nn.Linear(self.seq_len, self.seq_len)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b = int(z.shape[0])
        x = self.embed(z).reshape(b, self.ch, self.seq_len)
        h = self.c_up(x.transpose(1, 2)).transpose(1, 2)
        inv_rms = h.pow(2).mean(dim=1, keepdim=True).add(1e-5).rsqrt()
        h = F.silu(h * inv_rms * self.rmsnorm_w.view(1, -1, 1))
        x = x + 0.5 * self.c_down(h.transpose(1, 2)).transpose(1, 2)
        p = self.p_mix(x)
        x = x + 0.5 * F.silu(p)
        return x.reshape(b, self.ch * self.seq_len)


class _Isomorphic3DConv1dCritic(nn.Module):
    """Native 3D [B, C=16, L=16] Conv1d(k=1) + RMSNorm + SiLU critic."""

    def __init__(self, ch: int = 16, seq_len: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.ch = int(ch)
        self.seq_len = int(seq_len)
        self.c_up = nn.Conv1d(self.ch, int(hidden), kernel_size=1)
        self.rmsnorm_w = nn.Parameter(torch.ones(int(hidden)))
        self.c_down = nn.Conv1d(int(hidden), self.ch, kernel_size=1)
        self.p_mix = nn.Conv1d(self.seq_len, self.seq_len, kernel_size=1)
        self.head = nn.Linear(self.ch * self.seq_len, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = int(x.shape[0])
        h = self.c_up(x)
        inv_rms = h.pow(2).mean(dim=1, keepdim=True).add(1e-5).rsqrt()
        h = F.silu(h * inv_rms * self.rmsnorm_w.view(1, -1, 1))
        y = x + 0.5 * self.c_down(h)
        p = self.p_mix(y.transpose(1, 2))
        y = y + 0.5 * F.silu(p).transpose(1, 2)
        return self.head(y.reshape(b, self.ch * self.seq_len))


class _Isomorphic2DLinearCritic(nn.Module):
    """Mathematically isomorphic flat 2D [B, 256] Linear twin of _Isomorphic3DConv1dCritic."""

    def __init__(self, ch: int = 16, seq_len: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.ch = int(ch)
        self.seq_len = int(seq_len)
        self.c_up = nn.Linear(self.ch, int(hidden))
        self.rmsnorm_w = nn.Parameter(torch.ones(int(hidden)))
        self.c_down = nn.Linear(int(hidden), self.ch)
        self.p_mix = nn.Linear(self.seq_len, self.seq_len)
        self.head = nn.Linear(self.ch * self.seq_len, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = int(x.shape[0])
        x3 = x.reshape(b, self.ch, self.seq_len)
        h = self.c_up(x3.transpose(1, 2)).transpose(1, 2)
        inv_rms = h.pow(2).mean(dim=1, keepdim=True).add(1e-5).rsqrt()
        h = F.silu(h * inv_rms * self.rmsnorm_w.view(1, -1, 1))
        y = x3 + 0.5 * self.c_down(h.transpose(1, 2)).transpose(1, 2)
        p = self.p_mix(y)
        y = y + 0.5 * F.silu(p)
        return self.head(y.reshape(b, self.ch * self.seq_len))


# Register custom task module parameter declarations for deterministic_orthogonal_.
init.register(
    _RoPETransformerBlock,
    lambda m: {k: init.KEEP for k in ("n1", "n2") if getattr(m, k, None) is not None},
)
init.register(
    _SeqTransformerGenerator,
    lambda m: ({"ctx_pos": init.Normal(0.0, 0.10)} if getattr(m, "ctx_pos", None) is not None else {}),
)
init.register(
    _SeqTransformerCritic,
    lambda m: {
        "pos_emb": init.Normal(0.0, 0.05),
        **({"ctx_pos": init.Normal(0.0, 0.10)} if getattr(m, "ctx_pos", None) is not None else {}),
    },
)
for _iso_cls in (
    _Isomorphic3DConv1dGenerator,
    _Isomorphic2DLinearGenerator,
    _Isomorphic3DConv1dCritic,
    _Isomorphic2DLinearCritic,
):
    init.register(_iso_cls, {"rmsnorm_w": init.KEEP})


@torch.no_grad()
def _copy_isomorphic_3d_to_2d(src_3d: nn.Module, dst_2d: nn.Module) -> None:
    """Copy Conv1d(k=1) / Linear weights identically so |f_3d - f_2d| < 1e-6 at step 0."""
    src_params = dict(src_3d.named_parameters())
    for name, p_dst in dst_2d.named_parameters():
        p_src = src_params[name]
        if p_src.ndim == 3 and p_dst.ndim == 2 and p_src.shape[2] == 1:
            p_dst.copy_(p_src.squeeze(-1))
        else:
            p_dst.copy_(p_src)


class _Subspace16Mode3DLaw:
    """16-mode Haar-rotated 4D-subspace Gaussian mixture embedded in R^{16x16}."""

    def __init__(self, seed: int = DEFAULT_SEED, ch: int = 16, seq_len: int = 16, sigma: float = 0.08) -> None:
        self.ch = int(ch)
        self.seq_len = int(seq_len)
        self.dim = self.ch * self.seq_len
        self.sigma = float(sigma)
        g = torch.Generator(device="cpu").manual_seed(_seed_int("subspace16_geom", seed))
        mat = torch.randn((self.dim, 4), generator=g, dtype=torch.float32)
        q, _ = torch.linalg.qr(mat, mode="reduced")
        self.basis = q  # [256, 4] orthonormal
        # 16 well-separated vertices of {-1.2, +1.2}^4
        coords = []
        for idx in range(16):
            bits = [1.2 if ((idx >> b) & 1) else -1.2 for b in range(4)]
            coords.append(bits)
        self.centers_4d = torch.tensor(coords, dtype=torch.float32)  # [16, 4]
        self.centers_full = self.centers_4d @ self.basis.T  # [16, 256]

    def sample(self, n: int, rng: torch.Generator, *, device: torch.device) -> torch.Tensor:
        idx = torch.randint(0, 16, (int(n),), generator=rng)
        noise_4d = torch.randn((int(n), 4), generator=rng, dtype=torch.float32) * self.sigma
        pts_4d = self.centers_4d[idx] + noise_4d
        pts = pts_4d @ self.basis.T
        return pts.reshape(int(n), self.ch, self.seq_len).to(device)

    def score_arm(self, samples: torch.Tensor, ref_4d: torch.Tensor, *, seed: int) -> dict[str, float]:
        pts_flat = samples.detach().cpu().float().reshape(samples.shape[0], -1)
        proj = pts_flat @ self.basis  # [N, 4]
        dists = torch.cdist(proj, self.centers_4d, p=2.0)  # [N, 16]
        nn_dist, nn_idx = dists.min(dim=1)
        hq_mask = nn_dist <= (4.0 * math.sqrt(4.0) * self.sigma)  # <= 0.64
        hq = float(hq_mask.float().mean().item())
        counts = torch.bincount(nn_idx[hq_mask], minlength=16).float()
        min_occ = max(2.0, 0.25 * (float(samples.shape[0]) / 16.0))
        modes = float((counts >= min_occ).sum().item())
        sw1 = _sliced_w1(proj, ref_4d, seed=seed)
        return {"modes": modes, "hq": hq, "sw1": sw1}


def score_cap_3d_tensor_reshape_and_op_parity(
    samples_3d: torch.Tensor,
    samples_2d: torch.Tensor,
    law: _Subspace16Mode3DLaw,
    *,
    slope_3d: float,
    slope_2d: float,
    output_shape_ok: bool,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    ref_g = torch.Generator(device="cpu").manual_seed(_seed_int("t1_ref", seed))
    ref_3d = law.sample(max(256, int(samples_3d.shape[0])), ref_g, device=torch.device("cpu"))
    ref_4d = ref_3d.reshape(ref_3d.shape[0], -1) @ law.basis
    s3 = law.score_arm(samples_3d, ref_4d, seed=_seed_int("t1_sw3", seed))
    s2 = law.score_arm(samples_2d, ref_4d, seed=_seed_int("t1_sw2", seed))
    fin = float(torch.isfinite(samples_3d).all() and torch.isfinite(samples_2d).all())
    slope_ratio_log2 = (
        abs(math.log2(max(float(slope_3d), 1e-6) / max(float(slope_2d), 1e-6)))
        if (math.isfinite(slope_3d) and math.isfinite(slope_2d) and slope_3d > 0.0 and slope_2d > 0.0)
        else float("inf")
    )
    metrics = {
        "finite_fraction": fin,
        "output_shape_preserved": 1.0 if output_shape_ok else 0.0,
        "seq3d_modes": s3["modes"],
        "seq3d_hq": s3["hq"],
        "seq3d_sw1": s3["sw1"],
        "flat2d_modes": s2["modes"],
        "flat2d_hq": s2["hq"],
        "flat2d_sw1": s2["sw1"],
        "sw1_abs_diff": abs(s3["sw1"] - s2["sw1"]),
        "critic_slope_parity_log2": float(slope_ratio_log2),
        "seq3d_critic_slope_med": float(slope_3d),
        "flat2d_critic_slope_med": float(slope_2d),
    }
    passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["cap_3d_tensor_reshape_and_op_parity"])
    b2 = law.basis[:, :2]
    views = [
        {
            "kind": "scatter",
            "title": "Arm A: 3D [B,16,16] Conv1d(k=1) (2D Subspace Proj)",
            "target": _project_2d(ref_3d[:256], b2),
            "samples": _project_2d(samples_3d[:256], b2),
        },
        {
            "kind": "scatter",
            "title": "Arm B: Flat [B,256] Linear Twin (2D Subspace Proj)",
            "target": _project_2d(ref_3d[:256], b2),
            "samples": _project_2d(samples_2d[:256], b2),
        },
    ]
    return {"passed": passed, "failed_bounds": failed, "metrics": metrics, "margins": margins, "min_margin": min_margin, "views": views}


class _ReshapeParity3DFixture:
    api_components = ("GANTrainer", "Recipe", "MoGParticlePrior")

    def __init__(self, spec: dict[str, Any], recipe: Recipe, device: torch.device, seed: int, limit: int, components: Any) -> None:
        self.task_id = "cap_3d_tensor_reshape_and_op_parity"
        self.spec = deepcopy(spec)
        self.recipe = recipe
        self.device = device
        self.seed = int(seed)
        self.limit = int(limit)
        self.batch_size = int(spec["resources"]["batch_size"])
        self.law = _Subspace16Mode3DLaw(seed=seed)

        g_3d = _Isomorphic3DConv1dGenerator(z_dim=int(recipe.z_dim)).to(device)
        d_3d = _Isomorphic3DConv1dCritic().to(device)
        self.trainer = _make_gan_trainer_arm(
            recipe=recipe, gen=g_3d, disc=d_3d, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="seq3d", components=components, is_primary=True,
        )
        g_2d = _Isomorphic2DLinearGenerator(z_dim=int(recipe.z_dim)).to(device)
        d_2d = _Isomorphic2DLinearCritic().to(device)
        _copy_isomorphic_3d_to_2d(self.trainer.G, g_2d)
        _copy_isomorphic_3d_to_2d(self.trainer.D, d_2d)

        # Verify mathematical step-0 isomorphism < 1e-6 before any training update.
        with torch.no_grad():
            g_chk = torch.Generator(device="cpu").manual_seed(_seed_int("iso_check", seed))
            z_chk = torch.randn((8, int(recipe.z_dim)), generator=g_chk).to(device)
            x_chk = torch.randn((8, 16, 16), generator=g_chk).to(device)
            g_err = float((self.trainer.G(z_chk).reshape(8, 256) - g_2d(z_chk)).abs().max().item())
            d_err = float((self.trainer.D(x_chk) - d_2d(x_chk.reshape(8, 256))).abs().max().item())
            if g_err >= 1e-6 or d_err >= 1e-6:
                raise RuntimeError(f"step-0 3D/2D isomorphism check failed: g_err={g_err}, d_err={d_err}")
            self.step0_iso_err = max(g_err, d_err)

        prior_2d = _make_prior(recipe, spec["prior"], device=device, seed=seed, tag="flat2d", components=components)
        with torch.no_grad():
            unwrap_prior(prior_2d).z.copy_(unwrap_prior(self.trainer.prior).z)
        self.flat_trainer = _make_gan_trainer_arm(
            recipe=recipe, gen=g_2d, disc=d_2d, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="flat2d", components=components,
            is_primary=False, initialize=False, prior_override=prior_2d,
        )
        # Synchronize twin RNG initial states so both see identical prior/noise draws from step 1.
        for attr in ("latent_generator", "penalty_generator", "noise_generator", "input_noise_generator", "prior_noise_generator"):
            ga = getattr(self.trainer, attr, None)
            gb = getattr(self.flat_trainer, attr, None)
            if isinstance(ga, torch.Generator) and isinstance(gb, torch.Generator):
                gb.set_state(ga.get_state().clone())

        self.G, self.D, self.prior = self.trainer.G, self.trainer.D, self.trainer.prior
        self.opt_g, self.opt_d, self.penalty = self.trainer.opt_g, self.trainer.opt_d, self.trainer.penalty
        self.aux_trainers: dict[str, GANTrainer] = {"flat2d": self.flat_trainer}
        self.aux_components: dict[str, Any] = {}
        self.data_rng = torch.Generator(device="cpu").manual_seed(_seed_int("t1_data", seed))
        self._batch_sequence_sha256 = hashlib.sha256().hexdigest()

    @property
    def completed_steps(self) -> int:
        return int(self.trainer.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def step(self) -> dict[str, Any]:
        real_d = self.law.sample(self.batch_size, self.data_rng, device=self.device)
        real_g = self.law.sample(self.batch_size, self.data_rng, device=self.device)
        self._batch_sequence_sha256 = _chain_batch_hash(
            self._batch_sequence_sha256, real_d.detach().cpu().numpy().tobytes()[:256]
        )
        u3 = self.trainer.step(real_d, generator_real=real_g, collect_stats=True)
        u2 = self.flat_trainer.step(
            real_d.reshape(self.batch_size, 256),
            generator_real=real_g.reshape(self.batch_size, 256),
            collect_stats=True,
        )
        return {"seq3d": u3, "flat2d": u2, "penalty_stats": u3.get("penalty_stats")}

    def observe(self, *, n: int, seed: int) -> dict[str, Any]:
        eg1 = torch.Generator(device=self.device).manual_seed(_seed_int("t1_ev_3d", seed))
        eg2 = torch.Generator(device=self.device).manual_seed(_seed_int("t1_ev_3d", seed))
        with torch.no_grad():
            s3 = self.trainer.sample(int(n), output_noise=False, generator=eg1)
            s2 = self.flat_trainer.sample(int(n), output_noise=False, generator=eg2)
        shape_ok = (s3.ndim == 3 and tuple(s3.shape[1:]) == (16, 16) and s2.ndim == 2 and int(s2.shape[1]) == 256)
        panel_rng = torch.Generator(device="cpu").manual_seed(_seed_int("t1_panel", seed))
        xr_panel = self.law.sample(32, panel_rng, device=self.device)
        c3 = _public_critic_slope_and_margin(self.trainer.D, xr_panel, s3[:32])
        c2 = _public_critic_slope_and_margin(self.flat_trainer.D, xr_panel.reshape(32, 256), s2[:32])
        return score_cap_3d_tensor_reshape_and_op_parity(
            s3, s2, self.law,
            slope_3d=c3["raw_slope_med"], slope_2d=c2["raw_slope_med"],
            output_shape_ok=shape_ok, seed=seed,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "trainer": self.trainer.state_dict(),
            "flat_trainer": self.flat_trainer.state_dict(),
            "data_rng": self.data_rng.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION or state.get("task_id") != self.task_id:
            raise ValueError(f"incompatible checkpoint for {self.task_id}")
        self.trainer.load_state_dict(state["trainer"])
        self.flat_trainer.load_state_dict(state["flat_trainer"])
        self.data_rng.set_state(state["data_rng"].clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


# ---------------------------------------------------------------------------
# Task 2: cap_3d_discrete_cond_diversity (Finding 1 [P0])
# ---------------------------------------------------------------------------


class _BimodalDiscrete3DLaw:
    """Conditional bimodal 3D [B, 16, 16] sequences where E[Y|c] sits in an empty valley."""

    def __init__(self, *, num_classes: int, ctx_len: int, vocab_size: int = 32, seed: int = DEFAULT_SEED) -> None:
        self.num_classes = int(num_classes)
        self.ctx_len = int(ctx_len)
        self.vocab_size = int(vocab_size)
        self.seq_len = 16
        self.feat_dim = 16
        self.sigma = 0.02
        g = torch.Generator(device="cpu").manual_seed(_seed_int(f"bimodal_law:{num_classes}:{ctx_len}", seed))
        # Generate clean unit-scale conditional templates (||mu||_2 = 2.5) and orthogonal bimodal branches
        # (||delta||_2 = 2.0, R_data = 3.22), decoupling F1 discrete diversity from F2 high-radius saturation.
        raw_mu = torch.randn((self.num_classes, self.seq_len, self.feat_dim), generator=g)
        raw_del = torch.randn((self.num_classes, self.seq_len, self.feat_dim), generator=g)
        mu_f = raw_mu.reshape(self.num_classes, -1)
        mu_f = 2.5 * mu_f / mu_f.norm(dim=1, keepdim=True).clamp_min(1e-8)
        del_f = raw_del.reshape(self.num_classes, -1)
        proj = (del_f * mu_f).sum(dim=1, keepdim=True) / mu_f.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-8)
        del_f = del_f - proj * mu_f
        del_f = 2.0 * del_f / del_f.norm(dim=1, keepdim=True).clamp_min(1e-8)
        self.mu = mu_f.reshape(self.num_classes, self.seq_len, self.feat_dim)
        self.delta = del_f.reshape(self.num_classes, self.seq_len, self.feat_dim)

    def class_of(self, cond_ids: torch.Tensor) -> torch.Tensor:
        cid = cond_ids.long().reshape(cond_ids.shape[0], -1)
        if self.ctx_len == 1:
            return cid[:, 0] % self.num_classes
        return ((cid[:, 0] % 4) * 4 + (cid[:, 1] % 4)) % self.num_classes

    def sample(self, n: int, rng: torch.Generator, *, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.ctx_len == 1:
            cls = torch.randint(0, self.num_classes, (int(n),), generator=rng)
            cond = cls.unsqueeze(1).to(dtype=torch.int64)
        else:
            c0 = torch.randint(0, 4, (int(n), 1), generator=rng, dtype=torch.int64)
            c1 = torch.randint(0, 4, (int(n), 1), generator=rng, dtype=torch.int64)
            rest = torch.randint(0, self.vocab_size, (int(n), self.ctx_len - 2), generator=rng, dtype=torch.int64)
            cond = torch.cat((c0, c1, rest), dim=1)
            cls = self.class_of(cond)
        signs = torch.where(torch.randint(0, 2, (int(n),), generator=rng) == 1, 1.0, -1.0).view(int(n), 1, 1)
        eps = torch.randn((int(n), self.seq_len, self.feat_dim), generator=rng) * self.sigma
        x = self.mu[cls] + signs * self.delta[cls] + eps
        return x.to(device), cond.to(device)


def _score_bimodal_discrete_arm(
    gen_per_ctx: torch.Tensor,  # [C_eval, K_z, 16, 16]
    cond_eval: torch.Tensor,    # [C_eval, W]
    law: _BimodalDiscrete3DLaw,
) -> dict[str, float]:
    g = gen_per_ctx.detach().cpu().float()
    cls = law.class_of(cond_eval.detach().cpu())
    mu_t = law.mu[cls]        # [C_eval, 16, 16]
    del_t = law.delta[cls]    # [C_eval, 16, 16]
    c_ev, k_z = int(g.shape[0]), int(g.shape[1])

    # 1. Conditional mean template alignment cosine (average over z per context vs mu_t).
    g_mean = g.mean(dim=1).reshape(c_ev, -1)
    mu_flat = mu_t.reshape(c_ev, -1)
    cos_vals = F.cosine_similarity(g_mean, mu_flat, dim=1)
    template_cos = float(cos_vals.mean().item())

    # 2. Signed projection along delta(c) per draw: ideal draws land at +/-1.0.
    del_flat = del_t.reshape(c_ev, 1, -1)
    del_norm_sq = del_flat.pow(2).sum(dim=-1).clamp_min(1e-8)  # [C_eval, 1]
    resid = g.reshape(c_ev, k_z, -1) - mu_flat.unsqueeze(1)
    alpha = (resid * del_flat).sum(dim=-1) / del_norm_sq  # [C_eval, K_z], target in {-1, +1}

    # 3. Distance to nearest true conditional branch (mu +/- delta), normalized by ||delta||.
    d_pos = (resid - del_flat).norm(dim=-1) / del_norm_sq.sqrt()
    d_neg = (resid + del_flat).norm(dim=-1) / del_norm_sq.sqrt()
    d_min = torch.minimum(d_pos, d_neg)
    mode_hq = float((d_min <= 0.45).float().mean().item())

    # 4. Within-context z-diversity along delta(c) (std(alpha) / 1.0) and bimodal sign balance.
    z_div = float(alpha.std(dim=1, unbiased=False).mean().item())
    pos_frac = (alpha > 0.0).float().mean(dim=1)
    sign_bal = float(torch.minimum(pos_frac, 1.0 - pos_frac).mean().item())
    return {
        "cond_template_cos": template_cos,
        "cond_mode_hq": mode_hq,
        "cond_z_diversity_ratio": z_div,
        "cond_sign_balance": sign_bal,
    }


def score_cap_3d_discrete_cond_diversity(
    hc_gen: torch.Tensor,
    hc_cond: torch.Tensor,
    hc_law: _BimodalDiscrete3DLaw,
    lc_gen: torch.Tensor,
    lc_cond: torch.Tensor,
    lc_law: _BimodalDiscrete3DLaw,
    *,
    hc_slope: float,
    output_shape_ok: bool,
) -> dict[str, Any]:
    s_hc = _score_bimodal_discrete_arm(hc_gen, hc_cond, hc_law)
    s_lc = _score_bimodal_discrete_arm(lc_gen, lc_cond, lc_law)
    fin = float(torch.isfinite(hc_gen).all() and torch.isfinite(lc_gen).all())
    metrics = {
        "finite_fraction": fin,
        "output_shape_preserved": 1.0 if output_shape_ok else 0.0,
        "hc_cond_template_cos": s_hc["cond_template_cos"],
        "hc_cond_mode_hq": s_hc["cond_mode_hq"],
        "hc_cond_z_diversity_ratio": s_hc["cond_z_diversity_ratio"],
        "hc_cond_sign_balance": s_hc["cond_sign_balance"],
        "hc_critic_slope_med": float(hc_slope),
        "lc_cond_mode_hq": s_lc["cond_mode_hq"],
        "lc_cond_z_diversity_ratio": s_lc["cond_z_diversity_ratio"],
    }
    passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["cap_3d_discrete_cond_diversity"])
    cls0 = hc_law.class_of(hc_cond[:4].cpu())
    tgt_vis = torch.cat((hc_law.mu[cls0] + hc_law.delta[cls0], hc_law.mu[cls0] - hc_law.delta[cls0]), dim=0)
    gen_vis = hc_gen[:4, :2].reshape(8, 16, 16)
    views = [
        {
            "kind": "image",
            "title": "High-Card int64[B,16] 3D [16,16] Conditional Branches",
            "row_labels": ["Target (+/- Branches)", "Generated (2 z-draws/ctx)"],
            "target": _seq_to_heatmap_grid(tgt_vis, limit=8),
            "samples": _seq_to_heatmap_grid(gen_vis, limit=8),
        }
    ]
    return {"passed": passed, "failed_bounds": failed, "metrics": metrics, "margins": margins, "min_margin": min_margin, "views": views}


class _DiscreteCondDiversity3DFixture:
    api_components = ("Recipe", "MoGParticlePrior", "UpdatePolicy", "InputNoise", "bind_formulation_records")

    def __init__(self, spec: dict[str, Any], recipe: Recipe, device: torch.device, seed: int, limit: int, components: Any) -> None:
        self.task_id = "cap_3d_discrete_cond_diversity"
        self.spec = deepcopy(spec)
        self.recipe = recipe
        self.device = device
        self.seed = int(seed)
        self.limit = int(limit)
        self.batch_size = int(spec["resources"]["batch_size"])
        self.hc_law = _BimodalDiscrete3DLaw(num_classes=16, ctx_len=16, vocab_size=32, seed=seed)
        self.lc_law = _BimodalDiscrete3DLaw(num_classes=4, ctx_len=1, vocab_size=4, seed=seed + 1)

        g_hc = _init_module(
            _SeqTransformerGenerator(int(recipe.z_dim), 16, 16, d_model=64, n_heads=4, n_layers=2, vocab_size=32, ctx_len=16, use_norm=True),
            device=device, seed=seed, tag="hc_G", components=components,
        )
        d_hc = _init_module(
            _SeqTransformerCritic(16, 16, d_model=64, n_heads=4, n_layers=2, vocab_size=32, ctx_len=16, use_norm=True),
            device=device, seed=seed, tag="hc_D", components=components,
        )
        self.hc_arm = _ComponentArm(
            recipe=recipe, gen=g_hc, disc=d_hc, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="hc", components=components, is_primary=True,
        )

        g_lc = _init_module(
            _SeqTransformerGenerator(int(recipe.z_dim), 16, 16, d_model=64, n_heads=4, n_layers=2, vocab_size=4, ctx_len=1, use_norm=True),
            device=device, seed=seed, tag="lc_G", components=components,
        )
        d_lc = _init_module(
            _SeqTransformerCritic(16, 16, d_model=64, n_heads=4, n_layers=2, vocab_size=4, ctx_len=1, use_norm=True),
            device=device, seed=seed, tag="lc_D", components=components,
        )
        self.lc_arm = _ComponentArm(
            recipe=recipe, gen=g_lc, disc=d_lc, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="lc", components=components, is_primary=False,
        )

        self.G, self.D, self.prior = self.hc_arm.G, self.hc_arm.D, self.hc_arm.prior
        self.opt_g, self.opt_d, self.penalty = self.hc_arm.opt_g, self.hc_arm.opt_d, self.hc_arm.penalty
        self.aux_trainers: dict[str, Any] = {}
        self.aux_components: dict[str, _ComponentArm] = {"lc": self.lc_arm}
        self.data_rng = torch.Generator(device="cpu").manual_seed(_seed_int("t2_data", seed))
        self._batch_sequence_sha256 = hashlib.sha256().hexdigest()

    @property
    def completed_steps(self) -> int:
        return int(self.hc_arm.policy.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def step(self) -> dict[str, Any]:
        xr_d, c_d = self.hc_law.sample(self.batch_size, self.data_rng, device=self.device)
        xr_g, c_g = self.hc_law.sample(self.batch_size, self.data_rng, device=self.device)
        lr_d, lc_d = self.lc_law.sample(self.batch_size, self.data_rng, device=self.device)
        lr_g, lc_g = self.lc_law.sample(self.batch_size, self.data_rng, device=self.device)
        self._batch_sequence_sha256 = _chain_batch_hash(
            self._batch_sequence_sha256, c_d.detach().cpu().numpy().tobytes()[:128]
        )
        u_hc = self.hc_arm.step(
            xr_d, c_d, xr_g, c_g,
            gen_fn=lambda z, c, tr: self.hc_arm.call_gen(self.hc_arm.G, z, c, in_training_step=tr),
        )
        u_lc = self.lc_arm.step(
            lr_d, lc_d, lr_g, lc_g,
            gen_fn=lambda z, c, tr: self.lc_arm.call_gen(self.lc_arm.G, z, c, in_training_step=tr),
        )
        return {"hc": u_hc, "lc": u_lc, "penalty_stats": u_hc.get("penalty_stats")}

    def observe(self, *, n: int, seed: int) -> dict[str, Any]:
        c_eval = max(4, min(16, int(n) // 16))
        k_z = max(8, int(n) // c_eval)
        rng_ev = torch.Generator(device="cpu").manual_seed(_seed_int("t2_ev_ctx", seed))
        rng_z_hc = torch.Generator(device=self.device).manual_seed(_seed_int("t2_ev_zhc", seed))
        rng_z_lc = torch.Generator(device=self.device).manual_seed(_seed_int("t2_ev_zlc", seed))

        xr_hc, c_hc = self.hc_law.sample(c_eval, rng_ev, device=self.device)
        _, c_lc = self.lc_law.sample(c_eval, rng_ev, device=self.device)

        was_hc, was_lc = self.hc_arm.G.training, self.lc_arm.G.training
        self.hc_arm.G.eval()
        self.lc_arm.G.eval()
        try:
            with torch.no_grad():
                z_hc = _sample_prior_eval(self.hc_arm.prior, c_eval * k_z, rng_z_hc)
                c_hc_rep = c_hc.unsqueeze(1).expand(c_eval, k_z, 16).reshape(c_eval * k_z, 16)
                out_hc = self.hc_arm.G(z_hc, c_hc_rep)
                shape_ok = (out_hc.ndim == 3 and tuple(out_hc.shape[1:]) == (16, 16))
                hc_grid = out_hc.reshape(c_eval, k_z, 16, 16)

                z_lc = _sample_prior_eval(self.lc_arm.prior, c_eval * k_z, rng_z_lc)
                c_lc_rep = c_lc.unsqueeze(1).expand(c_eval, k_z, 1).reshape(c_eval * k_z, 1)
                out_lc = self.lc_arm.G(z_lc, c_lc_rep)
                shape_ok = shape_ok and (out_lc.ndim == 3 and tuple(out_lc.shape[1:]) == (16, 16))
                lc_grid = out_lc.reshape(c_eval, k_z, 16, 16)
        finally:
            self.hc_arm.G.train(was_hc)
            self.lc_arm.G.train(was_lc)

        c_obs = _public_critic_slope_and_margin(
            self.hc_arm.D, xr_hc, hc_grid[:, 0], c_real=c_hc, c_fake=c_hc, max_samples=c_eval,
        )
        return score_cap_3d_discrete_cond_diversity(
            hc_grid, c_hc, self.hc_law, lc_grid, c_lc, self.lc_law,
            hc_slope=c_obs["raw_slope_med"], output_shape_ok=shape_ok,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "hc_arm": self.hc_arm.state_dict(),
            "lc_arm": self.lc_arm.state_dict(),
            "data_rng": self.data_rng.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION or state.get("task_id") != self.task_id:
            raise ValueError(f"incompatible checkpoint for {self.task_id}")
        self.hc_arm.load_state_dict(state["hc_arm"])
        self.lc_arm.load_state_dict(state["lc_arm"])
        self.data_rng.set_state(state["data_rng"].clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


# ---------------------------------------------------------------------------
# Task 3: cap_3d_transformer_margin_saturation (Finding 2 [P0])
# ---------------------------------------------------------------------------


class _BipolarMotif3DLaw:
    """16 orthogonal Walsh-Hadamard bipolar 3D [B, 32, 16] sequence motifs at declared radius."""

    def __init__(self, *, scale: float = 1.0, sigma: float = 0.15) -> None:
        self.seq_len = 32
        self.feat_dim = 16
        self.scale = float(scale)
        self.sigma = float(sigma)
        # Deterministic 16x16 Sylvester-Walsh Hadamard matrix H_16 in {-1, +1}^{16x16}.
        h = torch.tensor([[1.0]], dtype=torch.float32)
        for _ in range(4):
            h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
        # Lift each of the 16 orthogonal 16D rows into [32, 16] with alternating sign pattern.
        motifs = []
        for m in range(16):
            row = h[m]  # [16]
            seq_pat = h[(m * 3 + 1) % 16].repeat(2)  # [32]
            motifs.append(torch.outer(seq_pat, row))  # [32, 16] in {-1, +1}
        self.motifs = torch.stack(motifs, dim=0) * self.scale  # [16, 32, 16]

    def sample(self, n: int, rng: torch.Generator, *, device: torch.device) -> torch.Tensor:
        idx = torch.randint(0, 16, (int(n),), generator=rng)
        noise = torch.randn((int(n), self.seq_len, self.feat_dim), generator=rng) * (self.sigma * self.scale)
        return (self.motifs[idx] + noise).to(device)

    def score_samples(self, samples: torch.Tensor) -> dict[str, float]:
        s = samples.detach().cpu().float().reshape(samples.shape[0], -1) / max(self.scale, 1e-12)
        m = self.motifs.reshape(16, -1) / max(self.scale, 1e-12)
        # RMS per-coordinate distance to nearest motif (0.0 on exact motif, ~0.15 on target, ~1.41 between motifs).
        dists = torch.cdist(s, m, p=2.0) / math.sqrt(float(self.seq_len * self.feat_dim))
        nn_d, nn_idx = dists.min(dim=1)
        hq_mask = nn_d <= 0.45
        seq_hq = float(hq_mask.float().mean().item())
        counts = torch.bincount(nn_idx[hq_mask], minlength=16).float()
        min_occ = max(2.0, 0.25 * (float(samples.shape[0]) / 16.0))
        modes = float((counts >= min_occ).sum().item())
        probs = counts / counts.sum().clamp_min(1.0)
        mass_tv = float(0.5 * (probs - (1.0 / 16.0)).abs().sum().item()) if counts.sum().item() > 0 else 1.0
        return {"modes": modes, "seq_hq": seq_hq, "mass_tv": mass_tv}


def score_cap_3d_transformer_margin_saturation(
    hr_samples: torch.Tensor,
    ur_samples: torch.Tensor,
    hr_law: _BipolarMotif3DLaw,
    ur_law: _BipolarMotif3DLaw,
    *,
    hr_obs: dict[str, float],
    ur_obs: dict[str, float],
    output_shape_ok: bool,
) -> dict[str, Any]:
    s_hr = hr_law.score_samples(hr_samples)
    s_ur = ur_law.score_samples(ur_samples)
    fin = float(torch.isfinite(hr_samples).all() and torch.isfinite(ur_samples).all())
    m_ratio = max(float(hr_obs["margin_p95"]), 0.2) / max(float(ur_obs["margin_p95"]), 0.2)
    metrics = {
        "finite_fraction": fin,
        "output_shape_preserved": 1.0 if output_shape_ok else 0.0,
        "hr_modes": s_hr["modes"],
        "hr_seq_hq": s_hr["seq_hq"],
        "hr_mass_tv": s_hr["mass_tv"],
        "hr_margin_p95": float(hr_obs["margin_p95"]),
        "hr_logit_sat_frac": float(hr_obs["logit_sat_frac"]),
        "hr_whitened_slope_med": float(hr_obs["whitened_slope_med"]),
        "hr_whitened_slope_p95": float(hr_obs["whitened_slope_p95"]),
        "hr_logit_gauge_abs": float(hr_obs["logit_gauge_abs"]),
        "ur_modes": s_ur["modes"],
        "ur_seq_hq": s_ur["seq_hq"],
        "ur_whitened_slope_med": float(ur_obs["whitened_slope_med"]),
        "scale_pair_margin_ratio": float(m_ratio),
    }
    passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["cap_3d_transformer_margin_saturation"])
    views = [
        {
            "kind": "image",
            "title": "High-Radius R=22.6 3D [32,16] Zero-Norm Transformer Sequences",
            "row_labels": ["Target Motifs", "Generated Samples"],
            "target": _seq_to_heatmap_grid(hr_law.motifs[:8], limit=8),
            "samples": _seq_to_heatmap_grid(hr_samples[:8], limit=8),
        }
    ]
    return {"passed": passed, "failed_bounds": failed, "metrics": metrics, "margins": margins, "min_margin": min_margin, "views": views}


class _TransformerMarginSat3DFixture:
    api_components = ("GANTrainer", "Recipe", "MoGParticlePrior")

    def __init__(self, spec: dict[str, Any], recipe: Recipe, device: torch.device, seed: int, limit: int, components: Any) -> None:
        self.task_id = "cap_3d_transformer_margin_saturation"
        self.spec = deepcopy(spec)
        self.recipe = recipe
        self.device = device
        self.seed = int(seed)
        self.limit = int(limit)
        self.batch_size = int(spec["resources"]["batch_size"])
        self.hr_law = _BipolarMotif3DLaw(scale=1.0, sigma=0.15)
        self.unit_scale = 1.0 / math.sqrt(32.0 * 16.0)
        self.ur_law = _BipolarMotif3DLaw(scale=self.unit_scale, sigma=0.15)

        g_hr = _SeqTransformerGenerator(int(recipe.z_dim), 32, 16, d_model=64, n_heads=4, n_layers=2, use_norm=False, out_scale=1.0).to(device)
        d_hr = _SeqTransformerCritic(32, 16, d_model=64, n_heads=4, n_layers=2, use_norm=False, in_scale=1.0).to(device)
        self.trainer = _make_gan_trainer_arm(
            recipe=recipe, gen=g_hr, disc=d_hr, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="hr3d", components=components, is_primary=True,
        )

        # Unit-radius twin with matching scaled output/input gain so step-0 function matches up to unit rescaling.
        g_ur = _SeqTransformerGenerator(int(recipe.z_dim), 32, 16, d_model=64, n_heads=4, n_layers=2, use_norm=False, out_scale=self.unit_scale).to(device)
        d_ur = _SeqTransformerCritic(32, 16, d_model=64, n_heads=4, n_layers=2, use_norm=False, in_scale=1.0 / self.unit_scale).to(device)
        g_ur.load_state_dict(self.trainer.G.state_dict())
        d_ur.load_state_dict(self.trainer.D.state_dict())
        prior_ur = _make_prior(recipe, spec["prior"], device=device, seed=seed, tag="ur3d", components=components)
        with torch.no_grad():
            unwrap_prior(prior_ur).z.copy_(unwrap_prior(self.trainer.prior).z)
        self.ur_trainer = _make_gan_trainer_arm(
            recipe=recipe, gen=g_ur, disc=d_ur, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="ur3d", components=components,
            is_primary=False, initialize=False, prior_override=prior_ur,
        )

        self.G, self.D, self.prior = self.trainer.G, self.trainer.D, self.trainer.prior
        self.opt_g, self.opt_d, self.penalty = self.trainer.opt_g, self.trainer.opt_d, self.trainer.penalty
        self.aux_trainers: dict[str, GANTrainer] = {"unit_radius": self.ur_trainer}
        self.aux_components: dict[str, Any] = {}
        self.data_rng = torch.Generator(device="cpu").manual_seed(_seed_int("t3_data", seed))
        self._batch_sequence_sha256 = hashlib.sha256().hexdigest()

    @property
    def completed_steps(self) -> int:
        return int(self.trainer.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def step(self) -> dict[str, Any]:
        real_d = self.hr_law.sample(self.batch_size, self.data_rng, device=self.device)
        real_g = self.hr_law.sample(self.batch_size, self.data_rng, device=self.device)
        self._batch_sequence_sha256 = _chain_batch_hash(
            self._batch_sequence_sha256, real_d.detach().cpu().numpy().tobytes()[:256]
        )
        u_hr = self.trainer.step(real_d, generator_real=real_g, collect_stats=True)
        u_ur = self.ur_trainer.step(real_d * self.unit_scale, generator_real=real_g * self.unit_scale, collect_stats=True)
        return {"hr": u_hr, "ur": u_ur, "penalty_stats": u_hr.get("penalty_stats")}

    def observe(self, *, n: int, seed: int) -> dict[str, Any]:
        eg_hr = torch.Generator(device=self.device).manual_seed(_seed_int("t3_ev_hr", seed))
        eg_ur = torch.Generator(device=self.device).manual_seed(_seed_int("t3_ev_ur", seed))
        with torch.no_grad():
            s_hr = self.trainer.sample(int(n), output_noise=False, generator=eg_hr)
            s_ur = self.ur_trainer.sample(int(n), output_noise=False, generator=eg_ur)
        shape_ok = (s_hr.ndim == 3 and tuple(s_hr.shape[1:]) == (32, 16) and s_ur.ndim == 3 and tuple(s_ur.shape[1:]) == (32, 16))
        prng = torch.Generator(device="cpu").manual_seed(_seed_int("t3_panel", seed))
        xr_hr = self.hr_law.sample(32, prng, device=self.device)
        hr_obs = _public_critic_slope_and_margin(self.trainer.D, xr_hr, s_hr[:32])
        ur_obs = _public_critic_slope_and_margin(self.ur_trainer.D, xr_hr * self.unit_scale, s_ur[:32])
        return score_cap_3d_transformer_margin_saturation(
            s_hr, s_ur, self.hr_law, self.ur_law,
            hr_obs=hr_obs, ur_obs=ur_obs, output_shape_ok=shape_ok,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "trainer": self.trainer.state_dict(),
            "ur_trainer": self.ur_trainer.state_dict(),
            "data_rng": self.data_rng.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION or state.get("task_id") != self.task_id:
            raise ValueError(f"incompatible checkpoint for {self.task_id}")
        self.trainer.load_state_dict(state["trainer"])
        self.ur_trainer.load_state_dict(state["ur_trainer"])
        self.data_rng.set_state(state["data_rng"].clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


# ---------------------------------------------------------------------------
# Task 4: cap_3d_sparse_critic_revival (Finding 3 [P1])
# ---------------------------------------------------------------------------


class _SparseOneHotSeqLaw:
    """4-class structured sparse 1-hot sequence law ({0,1} or {-1,+1}, 2 patterns/class)."""

    def __init__(self, *, seq_len: int, vocab: int, pm1: bool, num_classes: int = 4, seed: int = DEFAULT_SEED) -> None:
        self.seq_len = int(seq_len)
        self.vocab = int(vocab)
        self.pm1 = bool(pm1)
        self.num_classes = int(num_classes)
        g = torch.Generator(device="cpu").manual_seed(_seed_int(f"sparse_law:{seq_len}:{vocab}:{pm1}:{num_classes}", seed))
        # Build block-structured [num_classes, 2, seq_len] token patterns with disjoint class subsets
        # so sparse 1-hot targets stay strictly high-D/ultra-sparse while expressible by compact Transformers.
        n_blocks = 4 if self.seq_len <= 16 else 6
        blk_len = max(1, self.seq_len // n_blocks)
        patterns = torch.zeros((self.num_classes, 2, self.seq_len), dtype=torch.long)
        stride = max(2, self.vocab // self.num_classes)
        for c in range(self.num_classes):
            base = (c * stride) % self.vocab
            blk_toks_0 = (base + torch.randint(0, max(2, stride // 2), (n_blocks,), generator=g)) % self.vocab
            blk_toks_1 = (base + max(1, stride // 2) + torch.randint(0, max(2, stride - stride // 2), (n_blocks,), generator=g)) % self.vocab
            for bi in range(n_blocks):
                lo = bi * blk_len
                hi = self.seq_len if bi == n_blocks - 1 else min(self.seq_len, (bi + 1) * blk_len)
                patterns[c, 0, lo:hi] = blk_toks_0[bi]
                patterns[c, 1, lo:hi] = blk_toks_0[bi] if bi < (n_blocks // 2) else blk_toks_1[bi]
        self.patterns = patterns  # [C, 2, L]
        oh = F.one_hot(patterns, num_classes=self.vocab).float()
        self.targets = (2.0 * oh - 1.0) if self.pm1 else oh  # [C, 2, L, V]

    def sample(self, n: int, rng: torch.Generator, *, device: torch.device, flatten: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        cls = torch.randint(0, self.num_classes, (int(n),), generator=rng)
        br = torch.randint(0, 2, (int(n),), generator=rng)
        x = self.targets[cls, br].clone()
        x = x + torch.randn(x.shape, generator=rng) * (0.02 if not self.pm1 else 0.04)
        if flatten:
            x = x.reshape(int(n), -1)
        return x.to(device), cls.unsqueeze(1).to(device=device, dtype=torch.int64)

    def score(self, gen: torch.Tensor, cls_ids: torch.Tensor) -> dict[str, float]:
        x = gen.detach().cpu().float().reshape(gen.shape[0], self.seq_len, self.vocab)
        cls = cls_ids.detach().cpu().long().reshape(-1) % self.num_classes
        pred_tok = x.argmax(dim=-1)  # [N, L]
        peak_val = x.amax(dim=-1)    # [N, L]
        # Compare each generated sample against its class's 2 valid patterns.
        p0 = self.patterns[cls, 0]  # [N, L]
        p1 = self.patterns[cls, 1]  # [N, L]
        acc0 = (pred_tok == p0).float().mean(dim=1)
        acc1 = (pred_tok == p1).float().mean(dim=1)
        best_acc = torch.maximum(acc0, acc1)
        # Verify conditional class discriminability (nearest pattern across all classes matches cls).
        all_p = self.patterns.reshape(-1, self.seq_len)  # [16, L]
        matches = (pred_tok.unsqueeze(1) == all_p.unsqueeze(0)).float().mean(dim=-1)  # [N, 16]
        best_flat = matches.argmax(dim=1)
        pred_cls = best_flat // 2
        cond_pat_acc = float((pred_cls == cls).float().mean().item())
        return {
            "token_peak_acc": float(best_acc.mean().item()),
            "active_peak_height": float(peak_val.mean().item()),
            "cond_pattern_acc": cond_pat_acc,
        }


class _FlatSparseGenerator(nn.Module):
    def __init__(self, z_dim: int, out_dim: int, num_classes: int = 8, hidden: int = 128) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(num_classes), 32)
        self.net = nn.Sequential(
            nn.Linear(int(z_dim) + 32, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(out_dim)),
        )

    def forward(self, z: torch.Tensor, cond_ids: torch.Tensor) -> torch.Tensor:
        c = self.emb(cond_ids.long().reshape(-1))
        return self.net(torch.cat((z, c), dim=-1))


class _FlatSparseCritic(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 4, hidden: int = 192) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.emb = nn.Embedding(int(num_classes), 32)
        self.feat = nn.Sequential(
            nn.Linear(int(in_dim) + 32, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
        )
        self.head = nn.Linear(self.hidden, 1)
        self.cond_proj = nn.Linear(32, self.hidden)

    def forward(self, x: torch.Tensor, cond_ids: torch.Tensor) -> torch.Tensor:
        c = self.emb(cond_ids.long().reshape(-1))
        h = self.feat(torch.cat((x.reshape(x.shape[0], -1), c), dim=-1))
        return self.head(h) + (self.cond_proj(c) * h).sum(dim=-1, keepdim=True) / math.sqrt(float(self.hidden))


def score_cap_3d_sparse_critic_revival(
    s01_gen: torch.Tensor,
    s01_cls: torch.Tensor,
    s01_law: _SparseOneHotSeqLaw,
    pm1_gen: torch.Tensor,
    pm1_cls: torch.Tensor,
    pm1_law: _SparseOneHotSeqLaw,
    *,
    s01_slope: float,
    pm1_slope: float,
    output_shape_ok: bool,
) -> dict[str, Any]:
    r01 = s01_law.score(s01_gen, s01_cls)
    rpm = pm1_law.score(pm1_gen, pm1_cls)
    fin = float(torch.isfinite(s01_gen).all() and torch.isfinite(pm1_gen).all())
    metrics = {
        "finite_fraction": fin,
        "output_shape_preserved": 1.0 if output_shape_ok else 0.0,
        "s01_token_peak_acc": r01["token_peak_acc"],
        "s01_active_peak_height": r01["active_peak_height"],
        "s01_cond_pattern_acc": r01["cond_pattern_acc"],
        "s01_critic_whitened_slope_med": float(s01_slope),
        "pm1_token_peak_acc": rpm["token_peak_acc"],
        "pm1_active_peak_height": rpm["active_peak_height"],
        "pm1_cond_pattern_acc": rpm["cond_pattern_acc"],
        "pm1_critic_whitened_slope_med": float(pm1_slope),
    }
    passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["cap_3d_sparse_critic_revival"])
    cls_vis = s01_cls[:4].detach().cpu().long().reshape(-1) % s01_law.num_classes
    tgt_vis = s01_law.targets[cls_vis, 0][:, :, :32]
    gen_vis = s01_gen[:4].detach().cpu().float()[:, :, :32]
    views = [
        {
            "kind": "image",
            "title": "Sparse 3D [36,128] Simplex-01 Active Peaks (first 32 vocab)",
            "row_labels": ["Target 1-Hot", "Generated Output"],
            "target": _seq_to_heatmap_grid(tgt_vis, limit=4),
            "samples": _seq_to_heatmap_grid(gen_vis, limit=4),
        }
    ]
    return {"passed": passed, "failed_bounds": failed, "metrics": metrics, "margins": margins, "min_margin": min_margin, "views": views}


class _SparseCriticRevival3DFixture:
    api_components = ("Recipe", "MoGParticlePrior", "UpdatePolicy", "InputNoise", "bind_formulation_records")

    def __init__(self, spec: dict[str, Any], recipe: Recipe, device: torch.device, seed: int, limit: int, components: Any) -> None:
        self.task_id = "cap_3d_sparse_critic_revival"
        self.spec = deepcopy(spec)
        self.recipe = recipe
        self.device = device
        self.seed = int(seed)
        self.limit = int(limit)
        self.batch_size = int(spec["resources"]["batch_size"])
        self.s01_law = _SparseOneHotSeqLaw(seq_len=36, vocab=128, pm1=False, num_classes=4, seed=seed)
        self.pm1_law = _SparseOneHotSeqLaw(seq_len=16, vocab=72, pm1=True, num_classes=4, seed=seed + 1)

        g01 = _init_module(
            _SeqTransformerGenerator(int(recipe.z_dim), 36, 128, d_model=96, n_heads=4, n_layers=2, vocab_size=4, ctx_len=1, use_norm=False),
            device=device, seed=seed, tag="s01_G", components=components,
        )
        d01 = _init_module(
            _SeqTransformerCritic(36, 128, d_model=96, n_heads=4, n_layers=2, vocab_size=4, ctx_len=1, use_norm=False),
            device=device, seed=seed, tag="s01_D", components=components,
        )
        self.s01_arm = _ComponentArm(
            recipe=recipe, gen=g01, disc=d01, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="s01", components=components, is_primary=True,
        )

        gpm = _init_module(
            _FlatSparseGenerator(int(recipe.z_dim), 16 * 72, num_classes=4, hidden=192),
            device=device, seed=seed, tag="pm1_G", components=components,
        )
        dpm = _init_module(
            _FlatSparseCritic(16 * 72, num_classes=4, hidden=192),
            device=device, seed=seed, tag="pm1_D", components=components,
        )
        self.pm1_arm = _ComponentArm(
            recipe=recipe, gen=gpm, disc=dpm, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="pm1", components=components, is_primary=False,
        )

        self.G, self.D, self.prior = self.s01_arm.G, self.s01_arm.D, self.s01_arm.prior
        self.opt_g, self.opt_d, self.penalty = self.s01_arm.opt_g, self.s01_arm.opt_d, self.s01_arm.penalty
        self.aux_trainers: dict[str, Any] = {}
        self.aux_components: dict[str, _ComponentArm] = {"pm1": self.pm1_arm}
        self.data_rng = torch.Generator(device="cpu").manual_seed(_seed_int("t4_data", seed))
        self._batch_sequence_sha256 = hashlib.sha256().hexdigest()

    @property
    def completed_steps(self) -> int:
        return int(self.s01_arm.policy.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def step(self) -> dict[str, Any]:
        x01_d, c01_d = self.s01_law.sample(self.batch_size, self.data_rng, device=self.device, flatten=False)
        x01_g, c01_g = self.s01_law.sample(self.batch_size, self.data_rng, device=self.device, flatten=False)
        xpm_d, cpm_d = self.pm1_law.sample(self.batch_size, self.data_rng, device=self.device, flatten=True)
        xpm_g, cpm_g = self.pm1_law.sample(self.batch_size, self.data_rng, device=self.device, flatten=True)
        self._batch_sequence_sha256 = _chain_batch_hash(
            self._batch_sequence_sha256, c01_d.detach().cpu().numpy().tobytes()
        )
        u01 = self.s01_arm.step(
            x01_d, c01_d, x01_g, c01_g,
            gen_fn=lambda z, c, tr: self.s01_arm.call_gen(self.s01_arm.G, z, c, in_training_step=tr),
        )
        upm = self.pm1_arm.step(
            xpm_d, cpm_d, xpm_g, cpm_g,
            gen_fn=lambda z, c, tr: self.pm1_arm.call_gen(self.pm1_arm.G, z, c, in_training_step=tr),
        )
        return {"s01": u01, "pm1": upm, "penalty_stats": u01.get("penalty_stats")}

    def observe(self, *, n: int, seed: int) -> dict[str, Any]:
        rng_ev = torch.Generator(device="cpu").manual_seed(_seed_int("t4_ev_ctx", seed))
        rz01 = torch.Generator(device=self.device).manual_seed(_seed_int("t4_ev_z01", seed))
        rzpm = torch.Generator(device=self.device).manual_seed(_seed_int("t4_ev_zpm", seed))
        x01_r, c01 = self.s01_law.sample(int(n), rng_ev, device=self.device, flatten=False)
        xpm_r, cpm = self.pm1_law.sample(int(n), rng_ev, device=self.device, flatten=True)
        w01, wpm = self.s01_arm.G.training, self.pm1_arm.G.training
        self.s01_arm.G.eval()
        self.pm1_arm.G.eval()
        try:
            with torch.no_grad():
                g01 = self.s01_arm.G(_sample_prior_eval(self.s01_arm.prior, int(n), rz01), c01)
                gpm = self.pm1_arm.G(_sample_prior_eval(self.pm1_arm.prior, int(n), rzpm), cpm)
                shape_ok = (g01.ndim == 3 and tuple(g01.shape[1:]) == (36, 128))
        finally:
            self.s01_arm.G.train(w01)
            self.pm1_arm.G.train(wpm)
        obs01 = _public_critic_slope_and_margin(self.s01_arm.D, x01_r[:32], g01[:32], c_real=c01[:32], c_fake=c01[:32], max_samples=16)
        obspm = _public_critic_slope_and_margin(self.pm1_arm.D, xpm_r[:32], gpm[:32], c_real=cpm[:32], c_fake=cpm[:32], max_samples=16)
        return score_cap_3d_sparse_critic_revival(
            g01, c01, self.s01_law, gpm, cpm, self.pm1_law,
            s01_slope=obs01["whitened_slope_med"], pm1_slope=obspm["whitened_slope_med"],
            output_shape_ok=shape_ok,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "s01_arm": self.s01_arm.state_dict(),
            "pm1_arm": self.pm1_arm.state_dict(),
            "data_rng": self.data_rng.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION or state.get("task_id") != self.task_id:
            raise ValueError(f"incompatible checkpoint for {self.task_id}")
        self.s01_arm.load_state_dict(state["s01_arm"])
        self.pm1_arm.load_state_dict(state["pm1_arm"])
        self.data_rng.set_state(state["data_rng"].clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


# ---------------------------------------------------------------------------
# Task 5: cap_3d_discrete_thermal_settling (Finding 4 [P2])
# ---------------------------------------------------------------------------


class _GaussianSeq128Law:
    """Low-rank correlated 3D [B, 16, 8] (128D > 64) conditional Gaussian sequences."""

    def __init__(self, *, mode: str, seed: int = DEFAULT_SEED) -> None:
        self.mode = str(mode)  # "lowcard", "multitoken", "uncond"
        self.seq_len = 16
        self.feat_dim = 8
        self.dim = 128
        self.num_classes = 4
        self.ctx_len = 1 if self.mode == "lowcard" else (8 if self.mode == "multitoken" else 0)
        g = torch.Generator(device="cpu").manual_seed(_seed_int(f"gauss128:{mode}", seed))
        mat = torch.randn((self.dim, 4), generator=g)
        q, _ = torch.linalg.qr(mat, mode="reduced")
        self.basis = q  # [128, 4] orthonormal
        self.means_4d = torch.tensor(
            [[-1.0, -1.0, 0.5, -0.5], [1.0, -1.0, -0.5, 0.5], [-1.0, 1.0, -0.5, -0.5], [1.0, 1.0, 0.5, 0.5]],
            dtype=torch.float32,
        )
        # Correlated 4D covariance factor L (diag=0.09, off=0.03, rho=1/3).
        cov = torch.eye(4, dtype=torch.float32) * 0.06 + torch.full((4, 4), 0.03, dtype=torch.float32)
        self.chol = torch.linalg.cholesky(cov)
        self.target_cov_4d = self.chol @ self.chol.T
        self.target_cov_norm = max(float(self.target_cov_4d.norm().item()), 1e-8)

    def class_of(self, cond: torch.Tensor | None) -> torch.Tensor:
        if cond is None:
            return torch.zeros((1,), dtype=torch.long)
        return cond.long().reshape(cond.shape[0], -1)[:, 0] % self.num_classes

    def sample(self, n: int, rng: torch.Generator, *, device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
        eps4 = torch.randn((int(n), 4), generator=rng) @ self.chol.T
        if self.mode == "uncond":
            pts = (eps4 @ self.basis.T).reshape(int(n), self.seq_len, self.feat_dim)
            return pts.to(device), None
        cls = torch.randint(0, self.num_classes, (int(n),), generator=rng)
        if self.mode == "lowcard":
            cond = cls.unsqueeze(1).to(dtype=torch.int64)
        else:
            rest = torch.randint(0, 32, (int(n), self.ctx_len - 1), generator=rng, dtype=torch.int64)
            cond = torch.cat((cls.unsqueeze(1).to(dtype=torch.int64), rest), dim=1)
        pts4 = self.means_4d[cls] + eps4
        pts = (pts4 @ self.basis.T).reshape(int(n), self.seq_len, self.feat_dim)
        return pts.to(device), cond.to(device)

    def score_moments(self, gen: torch.Tensor, cond: torch.Tensor | None) -> tuple[float, float]:
        pts4 = gen.detach().cpu().float().reshape(gen.shape[0], -1) @ self.basis
        if self.mode == "uncond" or cond is None:
            mean_err = float(pts4.mean(dim=0).norm().item())
            centered = pts4 - pts4.mean(dim=0, keepdim=True)
            cov_g = (centered.T @ centered) / max(1, int(pts4.shape[0]) - 1)
            cov_err = float((cov_g - self.target_cov_4d).norm().item()) / self.target_cov_norm
            return mean_err, cov_err
        cls = self.class_of(cond.detach().cpu())
        resid = pts4 - self.means_4d[cls]
        per_cls_m = []
        for k in range(self.num_classes):
            mask = cls == k
            if int(mask.sum().item()) >= 4:
                per_cls_m.append(float(resid[mask].mean(dim=0).norm().item()))
        mean_err = float(sum(per_cls_m) / max(1, len(per_cls_m)))
        c_res = resid - resid.mean(dim=0, keepdim=True)
        cov_g = (c_res.T @ c_res) / max(1, int(c_res.shape[0]) - 1)
        cov_err = float((cov_g - self.target_cov_4d).norm().item()) / self.target_cov_norm
        return mean_err, cov_err


class _Thermal3DGenerator(nn.Module):
    def __init__(self, z_dim: int, seq_len: int = 16, feat_dim: int = 8, vocab_size: int = 0, hidden: int = 128) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.feat_dim = int(feat_dim)
        self.vocab_size = int(vocab_size)
        in_d = int(z_dim)
        if self.vocab_size > 0:
            self.emb = nn.Embedding(self.vocab_size, 16)
            in_d += 16
        else:
            self.emb = None
        self.fc = nn.Sequential(
            nn.Linear(in_d, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), self.seq_len * self.feat_dim),
        )

    def forward(self, z: torch.Tensor, cond_ids: torch.Tensor | None = None) -> torch.Tensor:
        if cond_ids is not None and self.emb is not None:
            cid = cond_ids.long().reshape(z.shape[0], -1)
            c_vec = self.emb(cid[:, 0]) + 0.1 * self.emb(cid).mean(dim=1)
            h = torch.cat((z, c_vec), dim=-1)
        else:
            h = z
        return self.fc(h).reshape(z.shape[0], self.seq_len, self.feat_dim)


class _Thermal3DCritic(nn.Module):
    def __init__(self, seq_len: int = 16, feat_dim: int = 8, vocab_size: int = 0, hidden: int = 128) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.feat_dim = int(feat_dim)
        self.vocab_size = int(vocab_size)
        self.hidden = int(hidden)
        in_d = self.seq_len * self.feat_dim
        if self.vocab_size > 0:
            self.emb = nn.Embedding(self.vocab_size, 16)
            self.cond_proj = nn.Linear(16, self.hidden)
            in_d += 16
        else:
            self.emb = None
            self.cond_proj = None
        self.feat = nn.Sequential(
            nn.Linear(in_d, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
        )
        self.head = nn.Linear(self.hidden, 1)

    def forward(self, x: torch.Tensor, cond_ids: torch.Tensor | None = None) -> torch.Tensor:
        xf = x.reshape(x.shape[0], -1)
        c_vec: torch.Tensor | None = None
        if cond_ids is not None and self.emb is not None:
            cid = cond_ids.long().reshape(x.shape[0], -1)
            c_vec = self.emb(cid[:, 0]) + 0.1 * self.emb(cid).mean(dim=1)
            xf = torch.cat((xf, c_vec), dim=-1)
        h = self.feat(xf)
        out = self.head(h)
        if c_vec is not None and self.cond_proj is not None:
            out = out + (self.cond_proj(c_vec) * h).sum(dim=-1, keepdim=True) / math.sqrt(float(self.hidden))
        return out


def _compute_late_settling(mean_hist: list[list[float]], jitter_hist: list[float], window: int = 50) -> tuple[float, float]:
    if not mean_hist:
        return 0.0, 0.0
    m_arr = np.asarray(mean_hist[-int(window):], dtype=np.float64)
    ptp = float(np.max(np.ptp(m_arr, axis=0))) if m_arr.shape[0] >= 2 else 0.0
    j_arr = np.asarray(jitter_hist[-int(window):], dtype=np.float64)
    j_rms = float(np.sqrt(np.mean(j_arr ** 2))) if j_arr.size else 0.0
    return ptp, j_rms


def score_cap_3d_discrete_thermal_settling(
    lc_gen: torch.Tensor, lc_cond: torch.Tensor, lc_law: _GaussianSeq128Law,
    mt_gen: torch.Tensor, mt_cond: torch.Tensor, mt_law: _GaussianSeq128Law,
    uc_gen: torch.Tensor, uc_law: _GaussianSeq128Law,
    *,
    lc_ptp: float, lc_jitter: float,
    mt_ptp: float, mt_jitter: float,
    uc_ptp: float, uc_jitter: float,
    output_shape_ok: bool,
) -> dict[str, Any]:
    lc_m, lc_c = lc_law.score_moments(lc_gen, lc_cond)
    mt_m, mt_c = mt_law.score_moments(mt_gen, mt_cond)
    uc_m, uc_c = uc_law.score_moments(uc_gen, None)
    fin = float(torch.isfinite(lc_gen).all() and torch.isfinite(mt_gen).all() and torch.isfinite(uc_gen).all())
    metrics = {
        "finite_fraction": fin,
        "output_shape_preserved": 1.0 if output_shape_ok else 0.0,
        "lc_mean_err": lc_m, "lc_cov_err": lc_c, "lc_late_mean_ptp": float(lc_ptp), "lc_late_step_jitter_rms": float(lc_jitter),
        "mt_mean_err": mt_m, "mt_cov_err": mt_c, "mt_late_mean_ptp": float(mt_ptp), "mt_late_step_jitter_rms": float(mt_jitter),
        "uc_mean_err": uc_m, "uc_cov_err": uc_c, "uc_late_mean_ptp": float(uc_ptp), "uc_late_step_jitter_rms": float(uc_jitter),
    }
    passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["cap_3d_discrete_thermal_settling"])
    ref_g = torch.Generator(device="cpu").manual_seed(_seed_int("t5_vis", DEFAULT_SEED))
    ref_mt, _ = mt_law.sample(256, ref_g, device=torch.device("cpu"))
    b2 = mt_law.basis[:, :2]
    views = [
        {
            "kind": "scatter",
            "title": "Multi-Token Discrete 3D [16,8] Settling (2D Subspace Proj)",
            "target": _project_2d(ref_mt, b2),
            "samples": _project_2d(mt_gen[:256], b2),
        },
        {
            "kind": "bar",
            "title": "Late Step Jitter RMS (Low-Card / Multi-Token / Uncond)",
            "target": np.array([0.005, 0.005, 0.005], dtype=np.float32),
            "samples": np.array([lc_jitter, mt_jitter, uc_jitter], dtype=np.float32),
        },
    ]
    return {"passed": passed, "failed_bounds": failed, "metrics": metrics, "margins": margins, "min_margin": min_margin, "views": views}


class _DiscreteThermalSettling3DFixture:
    api_components = ("Recipe", "MoGParticlePrior", "UpdatePolicy", "InputNoise", "bind_formulation_records")

    def __init__(self, spec: dict[str, Any], recipe: Recipe, device: torch.device, seed: int, limit: int, components: Any) -> None:
        self.task_id = "cap_3d_discrete_thermal_settling"
        self.spec = deepcopy(spec)
        self.recipe = recipe
        self.device = device
        self.seed = int(seed)
        self.limit = int(limit)
        self.batch_size = int(spec["resources"]["batch_size"])
        self.lc_law = _GaussianSeq128Law(mode="lowcard", seed=seed)
        self.mt_law = _GaussianSeq128Law(mode="multitoken", seed=seed + 1)
        self.uc_law = _GaussianSeq128Law(mode="uncond", seed=seed + 2)

        def _make_arm(tag: str, vocab: int, is_primary: bool, row_sem: str) -> _ComponentArm:
            gm = _init_module(_Thermal3DGenerator(int(recipe.z_dim), 16, 8, vocab_size=vocab, hidden=128), device=device, seed=seed, tag=f"{tag}_G", components=components)
            dm = _init_module(_Thermal3DCritic(16, 8, vocab_size=vocab, hidden=128), device=device, seed=seed, tag=f"{tag}_D", components=components)
            return _ComponentArm(
                recipe=recipe, gen=gm, disc=dm, prior_spec=spec["prior"],
                device=device, seed=seed, limit=limit, tag=tag, row_semantics=row_sem, components=components, is_primary=is_primary,
            )

        self.lc_arm = _make_arm("th_lc", 4, True, "conditional")
        self.mt_arm = _make_arm("th_mt", 32, False, "conditional")
        self.uc_arm = _make_arm("th_uc", 0, False, "independent")
        self.G, self.D, self.prior = self.lc_arm.G, self.lc_arm.D, self.lc_arm.prior
        self.opt_g, self.opt_d, self.penalty = self.lc_arm.opt_g, self.lc_arm.opt_d, self.lc_arm.penalty
        self.aux_trainers: dict[str, Any] = {}
        self.aux_components: dict[str, _ComponentArm] = {"mt": self.mt_arm, "uc": self.uc_arm}

        # Fixed read-only 128-draw probes measuring late mean drift & consecutive-step jitter in the 4D signal subspace.
        prng = torch.Generator(device="cpu").manual_seed(_seed_int("t5_probe", seed))
        self._probe_z = torch.randn((128, int(recipe.z_dim)), generator=prng).to(device)
        _, self._probe_lc = self.lc_law.sample(128, prng, device=device)
        _, self._probe_mt = self.mt_law.sample(128, prng, device=device)
        self._prev_out: dict[str, torch.Tensor | None] = {"lc": None, "mt": None, "uc": None}
        self._mean_hist: dict[str, list[list[float]]] = {"lc": [], "mt": [], "uc": []}
        self._jitter_hist: dict[str, list[float]] = {"lc": [], "mt": [], "uc": []}

        self.data_rng = torch.Generator(device="cpu").manual_seed(_seed_int("t5_data", seed))
        self._batch_sequence_sha256 = hashlib.sha256().hexdigest()

    @property
    def completed_steps(self) -> int:
        return int(self.lc_arm.policy.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    @torch.no_grad()
    def _track_probe(self, key: str, arm: _ComponentArm, law: _GaussianSeq128Law, cond: torch.Tensor | None) -> None:
        was_tr = arm.G.training
        arm.G.eval()
        try:
            out = arm.G(self._probe_z, cond) if cond is not None else arm.G(self._probe_z)
            proj = out.detach().cpu().float().reshape(out.shape[0], -1) @ law.basis
            mean_v = proj.mean(dim=0).tolist()
            self._mean_hist[key].append(mean_v)
            if len(self._mean_hist[key]) > 64:
                self._mean_hist[key] = self._mean_hist[key][-64:]
            prev = self._prev_out[key]
            if prev is not None:
                diff_rms = float((proj - prev).pow(2).mean().sqrt().item())
                self._jitter_hist[key].append(diff_rms)
                if len(self._jitter_hist[key]) > 64:
                    self._jitter_hist[key] = self._jitter_hist[key][-64:]
            self._prev_out[key] = proj.clone()
        finally:
            arm.G.train(was_tr)

    def step(self) -> dict[str, Any]:
        xl_d, cl_d = self.lc_law.sample(self.batch_size, self.data_rng, device=self.device)
        xl_g, cl_g = self.lc_law.sample(self.batch_size, self.data_rng, device=self.device)
        xm_d, cm_d = self.mt_law.sample(self.batch_size, self.data_rng, device=self.device)
        xm_g, cm_g = self.mt_law.sample(self.batch_size, self.data_rng, device=self.device)
        xu_d, _ = self.uc_law.sample(self.batch_size, self.data_rng, device=self.device)
        xu_g, _ = self.uc_law.sample(self.batch_size, self.data_rng, device=self.device)
        self._batch_sequence_sha256 = _chain_batch_hash(
            self._batch_sequence_sha256, xl_d.detach().cpu().numpy().tobytes()[:128]
        )

        ul = self.lc_arm.step(xl_d, cl_d, xl_g, cl_g, gen_fn=lambda z, c, tr: self.lc_arm.call_gen(self.lc_arm.G, z, c, in_training_step=tr))
        um = self.mt_arm.step(xm_d, cm_d, xm_g, cm_g, gen_fn=lambda z, c, tr: self.mt_arm.call_gen(self.mt_arm.G, z, c, in_training_step=tr))
        uu = self.uc_arm.step(xu_d, None, xu_g, None, gen_fn=lambda z, _c, tr: self.uc_arm.call_gen(self.uc_arm.G, z, None, in_training_step=tr))

        self._track_probe("lc", self.lc_arm, self.lc_law, self._probe_lc)
        self._track_probe("mt", self.mt_arm, self.mt_law, self._probe_mt)
        self._track_probe("uc", self.uc_arm, self.uc_law, None)
        return {"lc": ul, "mt": um, "uc": uu, "penalty_stats": ul.get("penalty_stats")}

    def observe(self, *, n: int, seed: int) -> dict[str, Any]:
        rng_ev = torch.Generator(device="cpu").manual_seed(_seed_int("t5_ev_ctx", seed))
        _, c_lc = self.lc_law.sample(int(n), rng_ev, device=self.device)
        _, c_mt = self.mt_law.sample(int(n), rng_ev, device=self.device)
        rz_l = torch.Generator(device=self.device).manual_seed(_seed_int("t5_zl", seed))
        rz_m = torch.Generator(device=self.device).manual_seed(_seed_int("t5_zm", seed))
        rz_u = torch.Generator(device=self.device).manual_seed(_seed_int("t5_zu", seed))
        wl, wm, wu = self.lc_arm.G.training, self.mt_arm.G.training, self.uc_arm.G.training
        self.lc_arm.G.eval()
        self.mt_arm.G.eval()
        self.uc_arm.G.eval()
        try:
            with torch.no_grad():
                gl = self.lc_arm.G(_sample_prior_eval(self.lc_arm.prior, int(n), rz_l), c_lc)
                gm = self.mt_arm.G(_sample_prior_eval(self.mt_arm.prior, int(n), rz_m), c_mt)
                gu = self.uc_arm.G(_sample_prior_eval(self.uc_arm.prior, int(n), rz_u), None)
                shape_ok = (
                    gl.ndim == 3 and tuple(gl.shape[1:]) == (16, 8)
                    and gm.ndim == 3 and tuple(gm.shape[1:]) == (16, 8)
                    and gu.ndim == 3 and tuple(gu.shape[1:]) == (16, 8)
                )
        finally:
            self.lc_arm.G.train(wl)
            self.mt_arm.G.train(wm)
            self.uc_arm.G.train(wu)
        lc_ptp, lc_j = _compute_late_settling(self._mean_hist["lc"], self._jitter_hist["lc"])
        mt_ptp, mt_j = _compute_late_settling(self._mean_hist["mt"], self._jitter_hist["mt"])
        uc_ptp, uc_j = _compute_late_settling(self._mean_hist["uc"], self._jitter_hist["uc"])
        assert c_lc is not None and c_mt is not None
        return score_cap_3d_discrete_thermal_settling(
            gl, c_lc, self.lc_law, gm, c_mt, self.mt_law, gu, self.uc_law,
            lc_ptp=lc_ptp, lc_jitter=lc_j, mt_ptp=mt_ptp, mt_jitter=mt_j, uc_ptp=uc_ptp, uc_jitter=uc_j,
            output_shape_ok=shape_ok,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "lc_arm": self.lc_arm.state_dict(),
            "mt_arm": self.mt_arm.state_dict(),
            "uc_arm": self.uc_arm.state_dict(),
            "prev_out": {k: (None if v is None else v.clone()) for k, v in self._prev_out.items()},
            "mean_hist": deepcopy(self._mean_hist),
            "jitter_hist": deepcopy(self._jitter_hist),
            "data_rng": self.data_rng.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION or state.get("task_id") != self.task_id:
            raise ValueError(f"incompatible checkpoint for {self.task_id}")
        self.lc_arm.load_state_dict(state["lc_arm"])
        self.mt_arm.load_state_dict(state["mt_arm"])
        self.uc_arm.load_state_dict(state["uc_arm"])
        self._prev_out = {k: (None if v is None else v.clone()) for k, v in state["prev_out"].items()}
        self._mean_hist = deepcopy(state["mean_hist"])
        self._jitter_hist = deepcopy(state["jitter_hist"])
        self.data_rng.set_state(state["data_rng"].clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


# ---------------------------------------------------------------------------
# Task 6: cap_3d_seq_probe_efficiency (Finding 5 [P2])
# ---------------------------------------------------------------------------


class _Periodic4ModeSeqLaw:
    """4-class discrete-conditioned 4-mode periodic 3D [B, 48, D] sequence law (R_data=3.0) across D_A=8 (384D) and D_B=24 (1152D)."""

    def __init__(self, *, seq_len: int = 48, feat_dim: int = 8) -> None:
        self.seq_len = int(seq_len)
        self.feat_dim = int(feat_dim)
        self.target_radius = 3.0
        self.sigma = 0.02
        t = torch.linspace(0.0, 2.0 * math.pi, self.seq_len, dtype=torch.float32).unsqueeze(1)
        ch = torch.linspace(0.0, math.pi, 8, dtype=torch.float32).unsqueeze(0)
        base_motifs = torch.stack([
            torch.sin(1.0 * t + ch),
            torch.cos(1.0 * t - ch),
            torch.sin(2.0 * t + 0.5 * ch),
            torch.cos(2.0 * t - 0.5 * ch),
        ], dim=0)  # [4, 48, 8]
        # Normalize each motif to Euclidean norm R_data = 3.0 over the 8 signal channels.
        norms = base_motifs.reshape(4, -1).norm(dim=1).view(4, 1, 1).clamp_min(1e-8)
        self.signal_motifs = self.target_radius * base_motifs / norms  # [4, 48, 8]

    def sample(self, n: int, rng: torch.Generator, *, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        cls = torch.randint(0, 4, (int(n),), generator=rng)
        sig = self.signal_motifs[cls] + torch.randn((int(n), self.seq_len, 8), generator=rng) * self.sigma
        if self.feat_dim > 8:
            nuis = torch.randn((int(n), self.seq_len, self.feat_dim - 8), generator=rng) * 0.01
            x = torch.cat((sig, nuis), dim=-1)
        else:
            x = sig
        return x.to(device), cls.unsqueeze(1).to(device=device, dtype=torch.int64)

    def score(self, samples: torch.Tensor) -> dict[str, float]:
        sig = samples.detach().cpu().float()[:, :, :8].reshape(samples.shape[0], -1)
        m = self.signal_motifs.reshape(4, -1)
        dists = torch.cdist(sig, m, p=2.0) / self.target_radius
        nn_d, nn_idx = dists.min(dim=1)
        hq_mask = nn_d <= 0.40
        seq_hq = float(hq_mask.float().mean().item())
        counts = torch.bincount(nn_idx[hq_mask], minlength=4).float()
        min_occ = max(2.0, 0.25 * (float(samples.shape[0]) / 4.0))
        modes = float((counts >= min_occ).sum().item())
        probs = counts / counts.sum().clamp_min(1.0)
        mass_tv = float(0.5 * (probs - 0.25).abs().sum().item()) if counts.sum().item() > 0 else 1.0
        return {"modes": modes, "seq_hq": seq_hq, "mass_tv": mass_tv}


def score_cap_3d_seq_probe_efficiency(
    a_samples: torch.Tensor,
    b_samples: torch.Tensor,
    a_law: _Periodic4ModeSeqLaw,
    b_law: _Periodic4ModeSeqLaw,
    *,
    a_ror_cos: float,
    a_ror_norm_ratio: float,
    a_d_fwds: float,
    b_d_fwds: float,
    output_shape_ok: bool,
) -> dict[str, Any]:
    sa = a_law.score(a_samples)
    sb = b_law.score(b_samples)
    fin = float(torch.isfinite(a_samples).all() and torch.isfinite(b_samples).all())
    cliff_ratio = float(a_d_fwds / max(float(b_d_fwds), 1e-6)) if (math.isfinite(a_d_fwds) and math.isfinite(b_d_fwds)) else float("inf")
    metrics = {
        "finite_fraction": fin,
        "output_shape_preserved": 1.0 if output_shape_ok else 0.0,
        "a_modes": sa["modes"],
        "a_seq_hq": sa["seq_hq"],
        "a_mass_tv": sa["mass_tv"],
        "b_modes": sb["modes"],
        "b_seq_hq": sb["seq_hq"],
        "a_penalty_grad_cos_ror": float(a_ror_cos),
        "a_penalty_grad_norm_ratio": float(a_ror_norm_ratio),
        "a_d_forwards_per_step": float(a_d_fwds),
        "b_d_forwards_per_step": float(b_d_fwds),
        "cliff_d_forward_ratio": float(cliff_ratio),
    }
    passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["cap_3d_seq_probe_efficiency"])
    views = [
        {
            "kind": "image",
            "title": "Arm A [48,8] (384D <= 1024) Periodic Sequences",
            "row_labels": ["Target Motifs", "Generated Samples"],
            "target": _seq_to_heatmap_grid(a_law.signal_motifs, limit=4),
            "samples": _seq_to_heatmap_grid(a_samples[:4], limit=4),
        },
        {
            "kind": "bar",
            "title": "Batch-Normalized D Forwards/Step (384D vs 1152D)",
            "target": np.array([8.0, 8.0], dtype=np.float32),
            "samples": np.array([a_d_fwds, b_d_fwds], dtype=np.float32),
        },
    ]
    return {"passed": passed, "failed_bounds": failed, "metrics": metrics, "margins": margins, "min_margin": min_margin, "views": views}


class _SeqProbeEfficiency3DFixture:
    api_components = ("Recipe", "MoGParticlePrior", "UpdatePolicy", "InputNoise", "bind_formulation_records")

    def __init__(self, spec: dict[str, Any], recipe: Recipe, device: torch.device, seed: int, limit: int, components: Any) -> None:
        self.task_id = "cap_3d_seq_probe_efficiency"
        self.spec = deepcopy(spec)
        self.recipe = recipe
        self.device = device
        self.seed = int(seed)
        self.limit = int(limit)
        self.batch_size = int(spec["resources"]["batch_size"])
        self.a_law = _Periodic4ModeSeqLaw(seq_len=48, feat_dim=8)
        self.b_law = _Periodic4ModeSeqLaw(seq_len=48, feat_dim=24)

        ga = _init_module(
            _SeqTransformerGenerator(int(recipe.z_dim), 48, 8, d_model=64, n_heads=4, n_layers=2, vocab_size=4, ctx_len=1, use_norm=True),
            device=device, seed=seed, tag="pe_a_G", components=components,
        )
        da = _init_module(
            _SeqTransformerCritic(48, 8, d_model=64, n_heads=4, n_layers=2, vocab_size=4, ctx_len=1, use_norm=True),
            device=device, seed=seed, tag="pe_a_D", components=components,
        )
        self.a_arm = _ComponentArm(
            recipe=recipe, gen=ga, disc=da, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="pe_a", row_semantics="conditional",
            components=components, is_primary=True, count_d_forwards=True,
        )

        gb = _init_module(
            _SeqTransformerGenerator(int(recipe.z_dim), 48, 24, d_model=64, n_heads=4, n_layers=2, vocab_size=4, ctx_len=1, use_norm=True),
            device=device, seed=seed, tag="pe_b_G", components=components,
        )
        db = _init_module(
            _SeqTransformerCritic(48, 24, d_model=64, n_heads=4, n_layers=2, vocab_size=4, ctx_len=1, use_norm=True),
            device=device, seed=seed, tag="pe_b_D", components=components,
        )
        self.b_arm = _ComponentArm(
            recipe=recipe, gen=gb, disc=db, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="pe_b", row_semantics="conditional",
            components=components, is_primary=False, count_d_forwards=True,
        )

        self.G, self.D, self.prior = self.a_arm.G, self.a_arm.D, self.a_arm.prior
        self.opt_g, self.opt_d, self.penalty = self.a_arm.opt_g, self.a_arm.opt_d, self.a_arm.penalty
        self.aux_trainers: dict[str, Any] = {}
        self.aux_components: dict[str, _ComponentArm] = {"above_cliff": self.b_arm}
        self.data_rng = torch.Generator(device="cpu").manual_seed(_seed_int("t6_data", seed))
        self._batch_sequence_sha256 = hashlib.sha256().hexdigest()

    @property
    def completed_steps(self) -> int:
        return int(self.a_arm.policy.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def step(self) -> dict[str, Any]:
        xa_d, ca_d = self.a_law.sample(self.batch_size, self.data_rng, device=self.device)
        xa_g, ca_g = self.a_law.sample(self.batch_size, self.data_rng, device=self.device)
        xb_d, cb_d = self.b_law.sample(self.batch_size, self.data_rng, device=self.device)
        xb_g, cb_g = self.b_law.sample(self.batch_size, self.data_rng, device=self.device)
        self._batch_sequence_sha256 = _chain_batch_hash(
            self._batch_sequence_sha256, xa_d.detach().cpu().numpy().tobytes()[:256]
        )
        ua = self.a_arm.step(xa_d, ca_d, xa_g, ca_g, gen_fn=lambda z, c, tr: self.a_arm.call_gen(self.a_arm.G, z, c, in_training_step=tr))
        ub = self.b_arm.step(xb_d, cb_d, xb_g, cb_g, gen_fn=lambda z, c, tr: self.b_arm.call_gen(self.b_arm.G, z, c, in_training_step=tr))
        return {"a": ua, "b": ub, "penalty_stats": ua.get("penalty_stats")}

    def observe(self, *, n: int, seed: int) -> dict[str, Any]:
        rng_ev = torch.Generator(device="cpu").manual_seed(_seed_int("t6_ev_ctx", seed))
        rza = torch.Generator(device=self.device).manual_seed(_seed_int("t6_za", seed))
        rzb = torch.Generator(device=self.device).manual_seed(_seed_int("t6_zb", seed))
        xa_r, ca_r = self.a_law.sample(int(n), rng_ev, device=self.device)
        _, cb_r = self.b_law.sample(int(n), rng_ev, device=self.device)
        wa, wb = self.a_arm.G.training, self.b_arm.G.training
        self.a_arm.G.eval()
        self.b_arm.G.eval()
        try:
            with torch.no_grad():
                ga = self.a_arm.G(_sample_prior_eval(self.a_arm.prior, int(n), rza), ca_r)
                gb = self.b_arm.G(_sample_prior_eval(self.b_arm.prior, int(n), rzb), cb_r)
                shape_ok = (ga.ndim == 3 and tuple(ga.shape[1:]) == (48, 8) and gb.ndim == 3 and tuple(gb.shape[1:]) == (48, 24))
        finally:
            self.a_arm.G.train(wa)
            self.b_arm.G.train(wb)
        cos_ror, norm_ratio = _stateless_penalty_ror_fidelity(
            self.a_arm.D, self.a_arm.penalty, xa_r[:8], ga[:8], ca_r[:8],
            seed=_seed_int("t6_ror", seed), num_probes=32,
        )
        assert self.a_arm.d_fwd_counter is not None and self.b_arm.d_fwd_counter is not None
        return score_cap_3d_seq_probe_efficiency(
            ga, gb, self.a_law, self.b_law,
            a_ror_cos=cos_ror, a_ror_norm_ratio=norm_ratio,
            a_d_fwds=self.a_arm.d_fwd_counter.mean_per_step,
            b_d_fwds=self.b_arm.d_fwd_counter.mean_per_step,
            output_shape_ok=shape_ok,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "a_arm": self.a_arm.state_dict(),
            "b_arm": self.b_arm.state_dict(),
            "data_rng": self.data_rng.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION or state.get("task_id") != self.task_id:
            raise ValueError(f"incompatible checkpoint for {self.task_id}")
        self.a_arm.load_state_dict(state["a_arm"])
        self.b_arm.load_state_dict(state["b_arm"])
        self.data_rng.set_state(state["data_rng"].clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


# ---------------------------------------------------------------------------
# Task 7: seq3d_bytegan_transformer_stretch (Tier-4 Compound Mini-ParticleLLM)
# ---------------------------------------------------------------------------


class _CompoundByteSeq3DLaw:
    """Conditional bimodal bipolar {-1,+1} 3D [B, 32, 16] (R=22.6) byte-sequence law."""

    def __init__(self, *, num_classes: int = 32, ctx_len: int = 32, vocab_size: int = 32, seed: int = DEFAULT_SEED) -> None:
        self.num_classes = int(num_classes)
        self.ctx_len = int(ctx_len)
        self.vocab_size = int(vocab_size)
        self.seq_len = 32
        self.feat_dim = 16
        self.sigma = 0.05
        g = torch.Generator(device="cpu").manual_seed(_seed_int("compound_byte_law", seed))
        # Each semantic class defines two distinct bipolar byte sequences b_+, b_- in {-1, +1}^{32x16}
        # sharing a 50% semantic prefix template (positions 0..15) and flipping positions 16..31 (+/-1).
        base = torch.where(torch.randint(0, 2, (self.num_classes, self.seq_len, self.feat_dim), generator=g) == 1, 1.0, -1.0)
        branch = base.clone()
        branch[:, 16:, :] = -branch[:, 16:, :]
        self.pos_seq = base      # [32, 32, 16] in {-1, +1}
        self.neg_seq = branch    # [32, 32, 16] in {-1, +1}
        self.mu = 0.5 * (self.pos_seq + self.neg_seq)      # non-zero on 0..15, 0 on 16..31
        self.delta = 0.5 * (self.pos_seq - self.neg_seq)   # 0 on 0..15, +/-1 on 16..31

    def class_of(self, cond_ids: torch.Tensor) -> torch.Tensor:
        cid = cond_ids.long().reshape(cond_ids.shape[0], -1)
        return ((cid[:, 0] % 8) * 4 + (cid[:, 1] % 4)) % self.num_classes

    def sample(self, n: int, rng: torch.Generator, *, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        c0 = torch.randint(0, 8, (int(n), 1), generator=rng, dtype=torch.int64)
        c1 = torch.randint(0, 4, (int(n), 1), generator=rng, dtype=torch.int64)
        rest = torch.randint(0, self.vocab_size, (int(n), self.ctx_len - 2), generator=rng, dtype=torch.int64)
        cond = torch.cat((c0, c1, rest), dim=1)
        cls = self.class_of(cond)
        use_pos = torch.randint(0, 2, (int(n),), generator=rng) == 1
        x = torch.where(use_pos.view(int(n), 1, 1), self.pos_seq[cls], self.neg_seq[cls])
        x = x + torch.randn(x.shape, generator=rng) * self.sigma
        return x.to(device), cond.to(device)


def score_seq3d_bytegan_transformer_stretch(
    gen_grid: torch.Tensor,   # [C_eval, K_z, 32, 16]
    cond_eval: torch.Tensor,  # [C_eval, 32]
    law: _CompoundByteSeq3DLaw,
    *,
    c_obs: dict[str, float],
    late_jitter: float,
    d_fwds: float,
    output_shape_ok: bool,
) -> dict[str, Any]:
    g = gen_grid.detach().cpu().float()
    cls = law.class_of(cond_eval.detach().cpu())
    c_ev, k_z = int(g.shape[0]), int(g.shape[1])
    mu_t = law.mu[cls]
    del_t = law.delta[cls]
    pos_t = law.pos_seq[cls]
    neg_t = law.neg_seq[cls]

    # Prefix template alignment on positions 0..15.
    g_pref = g[:, :, :16, :].mean(dim=1).reshape(c_ev, -1)
    mu_pref = mu_t[:, :16, :].reshape(c_ev, -1)
    template_cos = float(F.cosine_similarity(g_pref, mu_pref, dim=1).mean().item())

    # Branch projection on positions 16..31.
    del_tail = del_t[:, 16:, :].reshape(c_ev, 1, -1)
    g_tail = g[:, :, 16:, :].reshape(c_ev, k_z, -1)
    alpha = (g_tail * del_tail).sum(dim=-1) / del_tail.pow(2).sum(dim=-1).clamp_min(1e-8)
    z_div = float(alpha.std(dim=1, unbiased=False).mean().item())
    pos_frac = (alpha > 0.0).float().mean(dim=1)
    sign_bal = float(torch.minimum(pos_frac, 1.0 - pos_frac).mean().item())

    # Nearest branch distance & bipolar bit accuracy.
    d_pos = (g - pos_t.unsqueeze(1)).pow(2).mean(dim=(2, 3)).sqrt()
    d_neg = (g - neg_t.unsqueeze(1)).pow(2).mean(dim=(2, 3)).sqrt()
    d_min = torch.minimum(d_pos, d_neg)
    mode_hq = float((d_min <= 0.45).float().mean().item())
    bit_pos = (torch.sign(g) == pos_t.unsqueeze(1)).float().mean(dim=(2, 3))
    bit_neg = (torch.sign(g) == neg_t.unsqueeze(1)).float().mean(dim=(2, 3))
    token_bit_acc = float(torch.maximum(bit_pos, bit_neg).mean().item())

    fin = float(torch.isfinite(g).all())
    metrics = {
        "finite_fraction": fin,
        "output_shape_preserved": 1.0 if output_shape_ok else 0.0,
        "cond_template_cos": template_cos,
        "cond_mode_hq": mode_hq,
        "cond_z_diversity_ratio": z_div,
        "cond_sign_balance": sign_bal,
        "token_bit_acc": token_bit_acc,
        "margin_p95": float(c_obs["margin_p95"]),
        "logit_sat_frac": float(c_obs["logit_sat_frac"]),
        "critic_whitened_slope_med": float(c_obs["whitened_slope_med"]),
        "late_step_jitter_rms": float(late_jitter),
        "d_forwards_per_step": float(d_fwds),
    }
    passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["seq3d_bytegan_transformer_stretch"])
    tgt_vis = torch.cat((pos_t[:4], neg_t[:4]), dim=0)
    gen_vis = g[:4, :2].reshape(8, 32, 16)
    views = [
        {
            "kind": "image",
            "title": "Compound 3D [32,16] Zero-Norm ByteGAN Sequences",
            "row_labels": ["Target (+/- Byte Seqs)", "Generated (2 z-draws/ctx)"],
            "target": _seq_to_heatmap_grid(tgt_vis, limit=8),
            "samples": _seq_to_heatmap_grid(gen_vis, limit=8),
        }
    ]
    return {"passed": passed, "failed_bounds": failed, "metrics": metrics, "margins": margins, "min_margin": min_margin, "views": views}


class _CompoundByteGAN3DStretchFixture:
    api_components = ("Recipe", "MoGParticlePrior", "UpdatePolicy", "InputNoise", "bind_formulation_records")

    def __init__(self, spec: dict[str, Any], recipe: Recipe, device: torch.device, seed: int, limit: int, components: Any) -> None:
        self.task_id = "seq3d_bytegan_transformer_stretch"
        self.spec = deepcopy(spec)
        self.recipe = recipe
        self.device = device
        self.seed = int(seed)
        self.limit = int(limit)
        self.batch_size = int(spec["resources"]["batch_size"])
        self.law = _CompoundByteSeq3DLaw(num_classes=32, ctx_len=32, vocab_size=32, seed=seed)

        gm = _init_module(
            _SeqTransformerGenerator(int(recipe.z_dim), 32, 16, d_model=96, n_heads=4, n_layers=2, vocab_size=32, ctx_len=32, use_norm=False),
            device=device, seed=seed, tag="cbyte_G", components=components,
        )
        dm = _init_module(
            _SeqTransformerCritic(32, 16, d_model=96, n_heads=4, n_layers=2, vocab_size=32, ctx_len=32, use_norm=False),
            device=device, seed=seed, tag="cbyte_D", components=components,
        )
        self.arm = _ComponentArm(
            recipe=recipe, gen=gm, disc=dm, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="cbyte", components=components, is_primary=True, count_d_forwards=True,
        )
        self.G, self.D, self.prior = self.arm.G, self.arm.D, self.arm.prior
        self.opt_g, self.opt_d, self.penalty = self.arm.opt_g, self.arm.opt_d, self.arm.penalty
        self.aux_trainers: dict[str, Any] = {}
        self.aux_components: dict[str, Any] = {}

        prng = torch.Generator(device="cpu").manual_seed(_seed_int("t7_probe", seed))
        self._probe_z = torch.randn((16, int(recipe.z_dim)), generator=prng).to(device)
        _, self._probe_c = self.law.sample(16, prng, device=device)
        self._prev_out: torch.Tensor | None = None
        self._jitter_hist: list[float] = []
        self.data_rng = torch.Generator(device="cpu").manual_seed(_seed_int("t7_data", seed))
        self._batch_sequence_sha256 = hashlib.sha256().hexdigest()

    @property
    def completed_steps(self) -> int:
        return int(self.arm.policy.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def step(self) -> dict[str, Any]:
        xr_d, c_d = self.law.sample(self.batch_size, self.data_rng, device=self.device)
        xr_g, c_g = self.law.sample(self.batch_size, self.data_rng, device=self.device)
        self._batch_sequence_sha256 = _chain_batch_hash(
            self._batch_sequence_sha256, c_d.detach().cpu().numpy().tobytes()[:128]
        )
        u = self.arm.step(xr_d, c_d, xr_g, c_g, gen_fn=lambda z, c, tr: self.arm.call_gen(self.arm.G, z, c, in_training_step=tr))
        with torch.no_grad():
            was_tr = self.arm.G.training
            self.arm.G.eval()
            try:
                out = self.arm.G(self._probe_z, self._probe_c).detach().cpu().float()
                if self._prev_out is not None:
                    self._jitter_hist.append(float((out - self._prev_out).pow(2).mean().sqrt().item()))
                    if len(self._jitter_hist) > 64:
                        self._jitter_hist = self._jitter_hist[-64:]
                self._prev_out = out.clone()
            finally:
                self.arm.G.train(was_tr)
        return u

    def observe(self, *, n: int, seed: int) -> dict[str, Any]:
        c_eval = max(4, min(16, int(n) // 16))
        k_z = max(8, int(n) // c_eval)
        rng_ev = torch.Generator(device="cpu").manual_seed(_seed_int("t7_ev_ctx", seed))
        rng_z = torch.Generator(device=self.device).manual_seed(_seed_int("t7_ev_z", seed))
        xr, c_ev = self.law.sample(c_eval, rng_ev, device=self.device)
        was_tr = self.arm.G.training
        self.arm.G.eval()
        try:
            with torch.no_grad():
                z = _sample_prior_eval(self.arm.prior, c_eval * k_z, rng_z)
                c_rep = c_ev.unsqueeze(1).expand(c_eval, k_z, 32).reshape(c_eval * k_z, 32)
                out = self.arm.G(z, c_rep)
                shape_ok = (out.ndim == 3 and tuple(out.shape[1:]) == (32, 16))
                grid = out.reshape(c_eval, k_z, 32, 16)
        finally:
            self.arm.G.train(was_tr)
        c_obs = _public_critic_slope_and_margin(self.arm.D, xr, grid[:, 0], c_real=c_ev, c_fake=c_ev, max_samples=c_eval)
        j_arr = np.asarray(self._jitter_hist[-50:], dtype=np.float64)
        late_j = float(np.sqrt(np.mean(j_arr ** 2))) if j_arr.size else 0.0
        assert self.arm.d_fwd_counter is not None
        return score_seq3d_bytegan_transformer_stretch(
            grid, c_ev, self.law,
            c_obs=c_obs, late_jitter=late_j,
            d_fwds=self.arm.d_fwd_counter.mean_per_step,
            output_shape_ok=shape_ok,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "arm": self.arm.state_dict(),
            "prev_out": None if self._prev_out is None else self._prev_out.clone(),
            "jitter_hist": list(self._jitter_hist),
            "data_rng": self.data_rng.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION or state.get("task_id") != self.task_id:
            raise ValueError(f"incompatible checkpoint for {self.task_id}")
        self.arm.load_state_dict(state["arm"])
        p_out = state.get("prev_out")
        self._prev_out = None if p_out is None else p_out.clone()
        self._jitter_hist = list(state["jitter_hist"])
        self.data_rng.set_state(state["data_rng"].clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


# ---------------------------------------------------------------------------
# Task 8: cap_3d_small_strata_dispersion (dim <= 64, n_c = 4 diagonal dump)
# ---------------------------------------------------------------------------


class _SmallStrata3DLaw:
    """16-class continuous bimodal 3D [B, 4, 6] (24D <= 64) fibers with small n_c = 4 strata."""

    def __init__(self, *, num_classes: int = 16, seq_len: int = 4, feat_dim: int = 6, sigma: float = 0.30, seed: int = DEFAULT_SEED) -> None:
        self.num_classes = int(num_classes)
        self.seq_len = int(seq_len)
        self.feat_dim = int(feat_dim)
        self.dim = self.seq_len * self.feat_dim
        self.sigma = float(sigma)
        g = torch.Generator(device="cpu").manual_seed(_seed_int(f"small_strata:{num_classes}:{self.dim}", seed))
        mu = torch.randn((self.num_classes, self.dim), generator=g)
        self.mu = mu / mu.norm(dim=1, keepdim=True).clamp_min(1e-8) * 1.5
        delta = torch.randn((self.num_classes, self.dim), generator=g)
        delta = delta - ((delta * self.mu).sum(dim=1, keepdim=True) / (1.5 ** 2)) * self.mu
        self.delta = delta / delta.norm(dim=1, keepdim=True).clamp_min(1e-8) * 1.5
        self.delta_unit = self.delta / 1.5
        self.target_within_rms = math.sqrt(1.5 ** 2 + float(self.dim) * (self.sigma ** 2))
        self.target_pairwise_dist = self._reference_pairwise_dist(seed)

    def _reference_pairwise_dist(self, seed: int) -> float:
        g = torch.Generator(device="cpu").manual_seed(_seed_int("small_strata_pw_ref", seed))
        m = 64
        sgn = torch.where(torch.randint(0, 2, (self.num_classes, m, 1), generator=g) == 0, -1.0, 1.0)
        pts = self.mu.unsqueeze(1) + sgn * self.delta.unsqueeze(1) + self.sigma * torch.randn((self.num_classes, m, self.dim), generator=g)
        dmat = torch.cdist(pts, pts)
        mask = ~torch.eye(m, dtype=torch.bool).unsqueeze(0)
        return max(float(dmat.masked_select(mask).mean().item()), 1e-8)

    def sample(self, n: int, rng: torch.Generator, *, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        cls = torch.randint(0, self.num_classes, (int(n),), generator=rng)
        sgn = torch.where(torch.randint(0, 2, (int(n), 1), generator=rng) == 0, -1.0, 1.0)
        x = self.mu[cls] + sgn * self.delta[cls] + self.sigma * torch.randn((int(n), self.dim), generator=rng)
        return x.reshape(int(n), self.seq_len, self.feat_dim).to(device), cls.unsqueeze(1).to(device=device, dtype=torch.int64)


class _SmallStrata3DGenerator(nn.Module):
    def __init__(self, z_dim: int, num_classes: int = 16, seq_len: int = 4, feat_dim: int = 6, hidden: int = 128) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.feat_dim = int(feat_dim)
        self.emb = nn.Embedding(int(num_classes), 32)
        self.fc = nn.Sequential(
            nn.Linear(int(z_dim) + 32, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), self.seq_len * self.feat_dim),
        )

    def forward(self, z: torch.Tensor, cond_ids: torch.Tensor) -> torch.Tensor:
        ce = self.emb(cond_ids.long().reshape(-1))
        return self.fc(torch.cat((z, ce), dim=-1)).reshape(z.shape[0], self.seq_len, self.feat_dim)


class _SmallStrata3DCritic(nn.Module):
    def __init__(self, num_classes: int = 16, seq_len: int = 4, feat_dim: int = 6, hidden: int = 128) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.emb = nn.Embedding(int(num_classes), 32)
        self.feat = nn.Sequential(
            nn.Linear(int(seq_len) * int(feat_dim) + 32, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
        )
        self.head = nn.Linear(self.hidden, 1)
        self.cond_proj = nn.Linear(32, self.hidden)

    def forward(self, x: torch.Tensor, cond_ids: torch.Tensor) -> torch.Tensor:
        ce = self.emb(cond_ids.long().reshape(-1))
        h = self.feat(torch.cat((x.reshape(x.shape[0], -1), ce), dim=-1))
        return self.head(h) + (self.cond_proj(ce) * h).sum(dim=-1, keepdim=True) / math.sqrt(float(self.hidden))


def score_cap_3d_small_strata_dispersion(
    grid: torch.Tensor,
    law: _SmallStrata3DLaw,
    *,
    output_shape_ok: bool,
) -> dict[str, Any]:
    """Score [K, M, 4, 6] conditional samples across all K=16 small discrete strata."""
    fin = float(torch.isfinite(grid).all().item())
    arr = grid.detach().cpu().float().reshape(law.num_classes, -1, law.dim)
    m_cnt = int(arr.shape[1])
    if fin < 1.0 or m_cnt < 2:
        metrics = {
            "finite_fraction": fin,
            "output_shape_preserved": 1.0 if output_shape_ok else 0.0,
            "cond_mean_cos": 0.0,
            "cond_amp_ratio": 0.0,
            "cond_z_diversity_ratio": 0.0,
            "cond_pairwise_div_ratio": 0.0,
            "cond_sign_balance": 0.0,
        }
        passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["cap_3d_small_strata_dispersion"])
        return {"passed": passed, "failed_bounds": failed, "metrics": metrics, "margins": margins, "min_margin": min_margin, "views": []}

    m_hat = arr.mean(dim=1)
    mean_cos = float(F.cosine_similarity(m_hat, law.mu, dim=1).mean().item())
    amp_ratio = math.sqrt(float((arr - law.mu.unsqueeze(1)).square().sum(dim=-1).mean().item())) / law.target_within_rms
    z_div = math.sqrt(float((arr - m_hat.unsqueeze(1)).square().sum(dim=-1).mean().item())) / law.target_within_rms
    dmat = torch.cdist(arr, arr)
    off = ~torch.eye(m_cnt, dtype=torch.bool).unsqueeze(0)
    pw_div_ratio = float(dmat.masked_select(off).mean().item()) / law.target_pairwise_dist
    proj = ((arr - law.mu.unsqueeze(1)) * law.delta_unit.unsqueeze(1)).sum(dim=-1)
    sign_bal = float(torch.minimum((proj > 0.0).float().mean(dim=1), (proj < 0.0).float().mean(dim=1)).mean().item())
    metrics = {
        "finite_fraction": fin,
        "output_shape_preserved": 1.0 if output_shape_ok else 0.0,
        "cond_mean_cos": mean_cos,
        "cond_amp_ratio": float(amp_ratio),
        "cond_z_diversity_ratio": float(z_div),
        "cond_pairwise_div_ratio": float(pw_div_ratio),
        "cond_sign_balance": sign_bal,
    }
    passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["cap_3d_small_strata_dispersion"])
    b2 = torch.stack((law.delta_unit[0], law.mu[0] / 1.5), dim=1)
    vis_g = torch.Generator(device="cpu").manual_seed(_seed_int("t8_vis", DEFAULT_SEED))
    sgn_v = torch.where(torch.randint(0, 2, (128, 1), generator=vis_g) == 0, -1.0, 1.0)
    ref0 = law.mu[0:1] + sgn_v * law.delta[0:1] + law.sigma * torch.randn((128, law.dim), generator=vis_g)
    views = [
        {
            "kind": "scatter",
            "title": "Small-Stratum 24D Class-0 Fiber (delta vs mu axis)",
            "target": (ref0 @ b2).numpy(),
            "samples": (arr[0] @ b2).numpy(),
        },
        {
            "kind": "bar",
            "title": "Within-Class Dispersion Ratios (Amp / Z-Div / PW-Div / Sign)",
            "target": np.array([1.0, 1.0, 1.0, 0.5], dtype=np.float32),
            "samples": np.array([amp_ratio, z_div, pw_div_ratio, sign_bal], dtype=np.float32),
        },
    ]
    return {"passed": passed, "failed_bounds": failed, "metrics": metrics, "margins": margins, "min_margin": min_margin, "views": views}


class _SmallStrataDispersion3DFixture:
    api_components = ("Recipe", "MoGParticlePrior", "UpdatePolicy", "InputNoise", "bind_formulation_records")

    def __init__(self, spec: dict[str, Any], recipe: Recipe, device: torch.device, seed: int, limit: int, components: Any) -> None:
        self.task_id = "cap_3d_small_strata_dispersion"
        self.spec = deepcopy(spec)
        self.recipe = recipe
        self.device = device
        self.seed = int(seed)
        self.limit = int(limit)
        self.batch_size = int(spec["resources"]["batch_size"])
        self.law = _SmallStrata3DLaw(num_classes=16, seq_len=4, feat_dim=6, sigma=0.30, seed=seed)

        gm = _init_module(_SmallStrata3DGenerator(int(recipe.z_dim), 16, 4, 6, hidden=128), device=device, seed=seed, tag="ss_G", components=components)
        dm = _init_module(_SmallStrata3DCritic(16, 4, 6, hidden=128), device=device, seed=seed, tag="ss_D", components=components)
        self.arm = _ComponentArm(
            recipe=recipe, gen=gm, disc=dm, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="ss", row_semantics="conditional", components=components, is_primary=True,
        )
        self.G, self.D, self.prior = self.arm.G, self.arm.D, self.arm.prior
        self.opt_g, self.opt_d, self.penalty = self.arm.opt_g, self.arm.opt_d, self.arm.penalty
        self.aux_trainers: dict[str, Any] = {}
        self.aux_components: dict[str, _ComponentArm] = {}
        self.data_rng = torch.Generator(device="cpu").manual_seed(_seed_int("t8_data", seed))
        self._batch_sequence_sha256 = hashlib.sha256().hexdigest()

    @property
    def completed_steps(self) -> int:
        return int(self.arm.policy.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def step(self) -> dict[str, Any]:
        x_d, c_d = self.law.sample(self.batch_size, self.data_rng, device=self.device)
        x_g, c_g = self.law.sample(self.batch_size, self.data_rng, device=self.device)
        self._batch_sequence_sha256 = _chain_batch_hash(
            self._batch_sequence_sha256, c_d.detach().cpu().numpy().tobytes()
        )
        return self.arm.step(
            x_d, c_d, x_g, c_g,
            gen_fn=lambda z, c, tr: self.arm.call_gen(self.arm.G, z, c, in_training_step=tr),
        )

    def observe(self, *, n: int, seed: int) -> dict[str, Any]:
        k_cls = self.law.num_classes
        m_per = max(2, int(n) // k_cls)
        rng_z = torch.Generator(device=self.device).manual_seed(_seed_int("t8_ev_z", seed))
        c_ev = torch.arange(k_cls, device=self.device, dtype=torch.int64).repeat_interleave(m_per).unsqueeze(1)
        was_tr = self.arm.G.training
        self.arm.G.eval()
        try:
            with torch.no_grad():
                z = _sample_prior_eval(self.arm.prior, k_cls * m_per, rng_z)
                out = self.arm.G(z, c_ev)
                shape_ok = (out.ndim == 3 and tuple(out.shape[1:]) == (4, 6))
                grid = out.reshape(k_cls, m_per, 4, 6)
        finally:
            self.arm.G.train(was_tr)
        return score_cap_3d_small_strata_dispersion(grid, self.law, output_shape_ok=shape_ok)

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "arm": self.arm.state_dict(),
            "data_rng": self.data_rng.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION or state.get("task_id") != self.task_id:
            raise ValueError(f"incompatible checkpoint for {self.task_id}")
        self.arm.load_state_dict(state["arm"])
        self.data_rng.set_state(state["data_rng"].clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


# ---------------------------------------------------------------------------
# Task 9: cap_3d_mixed_cond_stratum_scaling (Mixed cont + high-K disc scaling)
# ---------------------------------------------------------------------------


class _ATenDispatchCounter(TorchDispatchMode):
    """Strictly read-only deterministic ATen op-dispatch counter (catches CPU loops & .item() syncs)."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        self.count += 1
        return func(*args, **(kwargs or {}))


class _MixedCondStratum3DLaw:
    """3D [B, 3, 4] (12D) mixed continuous R^2 + 2-token discrete int64[B, 2] Gaussian fiber law."""

    def __init__(self, *, high_k: bool, num_classes: int = 2, num_prefix_ids: int = 128, sigma: float = 0.30, seed: int = DEFAULT_SEED) -> None:
        self.high_k = bool(high_k)
        self.seq_len = 3
        self.feat_dim = 4
        self.dim = 12
        self.cont_dim = 2
        self.num_classes = int(num_classes)
        self.num_prefix_ids = int(num_prefix_ids)
        self.sigma = float(sigma)
        g = torch.Generator(device="cpu").manual_seed(_seed_int("mixed_stratum_law", seed))
        q, _ = torch.linalg.qr(torch.randn((self.dim, self.cont_dim + self.num_classes), generator=g), mode="reduced")
        self.a_mat = q[:, : self.cont_dim].T.contiguous() * 1.5  # [2, 12]
        self.mu_cls = q[:, self.cont_dim :].T.contiguous() * 1.5  # [2, 12]
        self.target_resid_rms = math.sqrt(float(self.dim) * (self.sigma ** 2))

    def sample(self, n: int, rng: torch.Generator, *, device: torch.device) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        c_cont = torch.randn((int(n), self.cont_dim), generator=rng)
        c0 = torch.randint(0, self.num_classes, (int(n), 1), generator=rng, dtype=torch.int64)
        c1 = (
            torch.randint(0, self.num_prefix_ids, (int(n), 1), generator=rng, dtype=torch.int64)
            if self.high_k
            else torch.zeros((int(n), 1), dtype=torch.int64)
        )
        c_disc = torch.cat((c0, c1), dim=1)
        y = c_cont @ self.a_mat + self.mu_cls[c0[:, 0]] + self.sigma * torch.randn((int(n), self.dim), generator=rng)
        return (
            y.reshape(int(n), self.seq_len, self.feat_dim).to(device),
            (c_cont.to(device), c_disc.to(device)),
        )

    def score_arm(self, gen: torch.Tensor, c_cont: torch.Tensor, c_disc: torch.Tensor) -> dict[str, float]:
        gf = gen.detach().cpu().float().reshape(gen.shape[0], self.dim)
        cc = c_cont.detach().cpu().float()
        c0 = c_disc.detach().cpu().long().reshape(gen.shape[0], -1)[:, 0] % self.num_classes
        tgt_c = cc @ self.a_mat
        tgt_d = self.mu_cls[c0]
        expected_mean = tgt_c + tgt_d
        # Unbiased OLS slope R^2: recovers 1.00 on true stochastic fibers without penalizing true noise eps.
        y_c = gf - tgt_d
        gram = cc.T @ cc + 1e-6 * torch.eye(self.cont_dim, dtype=torch.float32)
        a_hat = torch.linalg.solve(gram, cc.T @ y_c)
        cont_r2 = 1.0 - float((a_hat - self.a_mat).square().sum().item()) / max(float(self.a_mat.square().sum().item()), 1e-8)
        y_d = gf - tgt_c
        cos_vals = []
        for k in range(self.num_classes):
            mask = c0 == k
            if int(mask.sum().item()) >= 2:
                cos_vals.append(float(F.cosine_similarity(y_d[mask].mean(dim=0, keepdim=True), self.mu_cls[k : k + 1]).item()))
        disc_cos = float(sum(cos_vals) / max(1, len(cos_vals)))
        amp_ratio = math.sqrt(float((gf - expected_mean).square().sum(dim=-1).mean().item())) / self.target_resid_rms
        return {"cont_r2": cont_r2, "disc_cos": disc_cos, "amp_ratio": float(amp_ratio)}


class _MixedCond3DGenerator(nn.Module):
    def __init__(self, z_dim: int, cont_dim: int = 2, num_classes: int = 2, num_prefix_ids: int = 128, seq_len: int = 3, feat_dim: int = 4, hidden: int = 96) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.feat_dim = int(feat_dim)
        self.emb_cls = nn.Embedding(int(num_classes), 8)
        self.emb_id = nn.Embedding(int(num_prefix_ids), 8)
        self.fc = nn.Sequential(
            nn.Linear(int(z_dim) + int(cont_dim) + 8, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), self.seq_len * self.feat_dim),
        )

    def forward(self, z: torch.Tensor, c_cont: torch.Tensor, c_disc: torch.Tensor) -> torch.Tensor:
        cid = c_disc.long().reshape(z.shape[0], -1)
        cd = self.emb_cls(cid[:, 0]) + 0.1 * self.emb_id(cid[:, 1])
        return self.fc(torch.cat((z, c_cont, cd), dim=-1)).reshape(z.shape[0], self.seq_len, self.feat_dim)


class _MixedCond3DCritic(nn.Module):
    def __init__(self, cont_dim: int = 2, num_classes: int = 2, num_prefix_ids: int = 128, seq_len: int = 3, feat_dim: int = 4, hidden: int = 96) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.emb_cls = nn.Embedding(int(num_classes), 8)
        self.emb_id = nn.Embedding(int(num_prefix_ids), 8)
        self.feat = nn.Sequential(
            nn.Linear(int(seq_len) * int(feat_dim) + int(cont_dim) + 8, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
        )
        self.head = nn.Linear(self.hidden, 1)
        self.cond_proj = nn.Linear(int(cont_dim) + 8, self.hidden)

    def forward(self, x: torch.Tensor, c_cont: torch.Tensor, c_disc: torch.Tensor) -> torch.Tensor:
        cid = c_disc.long().reshape(x.shape[0], -1)
        cd = self.emb_cls(cid[:, 0]) + 0.1 * self.emb_id(cid[:, 1])
        c_all = torch.cat((c_cont, cd), dim=-1)
        h = self.feat(torch.cat((x.reshape(x.shape[0], -1), c_all), dim=-1))
        return self.head(h) + (self.cond_proj(c_all) * h).sum(dim=-1, keepdim=True) / math.sqrt(float(self.hidden))


def score_cap_3d_mixed_cond_stratum_scaling(
    hi_gen: torch.Tensor,
    hi_cont: torch.Tensor,
    hi_disc: torch.Tensor,
    hi_law: _MixedCondStratum3DLaw,
    lo_gen: torch.Tensor,
    lo_cont: torch.Tensor,
    lo_disc: torch.Tensor,
    lo_law: _MixedCondStratum3DLaw,
    *,
    late_to_early_op_ratio: float,
    high_over_low_op_ratio: float,
    output_shape_ok: bool,
) -> dict[str, Any]:
    fin = float(torch.isfinite(hi_gen).all().item() and torch.isfinite(lo_gen).all().item())
    rh = hi_law.score_arm(hi_gen, hi_cont, hi_disc) if fin == 1.0 else {"cont_r2": 0.0, "disc_cos": 0.0, "amp_ratio": 0.0}
    rl = lo_law.score_arm(lo_gen, lo_cont, lo_disc) if fin == 1.0 else {"cont_r2": 0.0, "disc_cos": 0.0, "amp_ratio": 0.0}
    metrics = {
        "finite_fraction": fin,
        "output_shape_preserved": 1.0 if output_shape_ok else 0.0,
        "high_k_cont_r2": rh["cont_r2"],
        "high_k_disc_cos": rh["disc_cos"],
        "high_k_amp_ratio": rh["amp_ratio"],
        "low_k_cont_r2": rl["cont_r2"],
        "low_k_disc_cos": rl["disc_cos"],
        "high_k_late_to_early_op_ratio": float(late_to_early_op_ratio),
        "high_k_over_low_k_op_ratio": float(high_over_low_op_ratio),
    }
    passed, failed, margins, min_margin = _evaluate_thresholds(metrics, THRESHOLDS["cap_3d_mixed_cond_stratum_scaling"])
    b2 = (hi_law.a_mat / 1.5).T
    ref_y = (hi_cont.detach().cpu().float() @ hi_law.a_mat + hi_law.mu_cls[hi_disc.detach().cpu().long()[:, 0] % 2])[:256]
    gen_y = hi_gen.detach().cpu().float().reshape(hi_gen.shape[0], hi_law.dim)[:256]
    views = [
        {
            "kind": "scatter",
            "title": "High-K (256 Strata) Continuous Drift Projection",
            "target": (ref_y @ b2).numpy(),
            "samples": (gen_y @ b2).numpy(),
        },
        {
            "kind": "bar",
            "title": "ATen Op Ratios (Late/Early & High-K/Low-K, <=1.50/1.75)",
            "target": np.array([1.0, 1.0], dtype=np.float32),
            "samples": np.array([min(float(late_to_early_op_ratio), 10.0), min(float(high_over_low_op_ratio), 10.0)], dtype=np.float32),
        },
    ]
    return {"passed": passed, "failed_bounds": failed, "metrics": metrics, "margins": margins, "min_margin": min_margin, "views": views}


class _MixedCondStratumScaling3DFixture:
    api_components = ("Recipe", "MoGParticlePrior", "UpdatePolicy", "InputNoise", "bind_formulation_records")

    def __init__(self, spec: dict[str, Any], recipe: Recipe, device: torch.device, seed: int, limit: int, components: Any) -> None:
        self.task_id = "cap_3d_mixed_cond_stratum_scaling"
        self.spec = deepcopy(spec)
        self.recipe = recipe
        self.device = device
        self.seed = int(seed)
        self.limit = int(limit)
        self.observations = int(spec.get("observations", 8))
        self.batch_size = int(spec["resources"]["batch_size"])
        self.hi_law = _MixedCondStratum3DLaw(high_k=True, seed=seed)
        self.lo_law = _MixedCondStratum3DLaw(high_k=False, seed=seed)

        gh = _init_module(_MixedCond3DGenerator(int(recipe.z_dim)), device=device, seed=seed, tag="mxh_G", components=components)
        dh = _init_module(_MixedCond3DCritic(), device=device, seed=seed, tag="mxh_D", components=components)
        self.hi_arm = _ComponentArm(
            recipe=recipe, gen=gh, disc=dh, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="mxh", row_semantics="conditional", components=components, is_primary=True,
        )
        gl = _init_module(_MixedCond3DGenerator(int(recipe.z_dim)), device=device, seed=seed, tag="mxl_G", components=components)
        dl = _init_module(_MixedCond3DCritic(), device=device, seed=seed, tag="mxl_D", components=components)
        self.lo_arm = _ComponentArm(
            recipe=recipe, gen=gl, disc=dl, prior_spec=spec["prior"],
            device=device, seed=seed, limit=limit, tag="mxl", row_semantics="conditional", components=components, is_primary=False,
        )
        self.G, self.D, self.prior = self.hi_arm.G, self.hi_arm.D, self.hi_arm.prior
        self.opt_g, self.opt_d, self.penalty = self.hi_arm.opt_g, self.hi_arm.opt_d, self.hi_arm.penalty
        self.aux_trainers: dict[str, Any] = {}
        self.aux_components: dict[str, _ComponentArm] = {"low_k": self.lo_arm}

        ckpts = {math.ceil(i * self.limit / max(1, self.observations)) for i in range(1, max(1, self.observations) + 1)}
        self._probe_steps = frozenset({s for s in ({8} | ckpts) if (s >= 3 or self.limit <= 2) and s <= self.limit})
        self._early_ops_high = 0
        self._last_ops_high = 0
        self._last_ops_low = 0
        self._max_late_ops_high = 0

        self.data_rng = torch.Generator(device="cpu").manual_seed(_seed_int("t9_data", seed))
        self._batch_sequence_sha256 = hashlib.sha256().hexdigest()

    @property
    def completed_steps(self) -> int:
        return int(self.hi_arm.policy.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def step(self) -> dict[str, Any]:
        step_idx = self.completed_steps + 1
        xh_d, ch_d = self.hi_law.sample(self.batch_size, self.data_rng, device=self.device)
        xh_g, ch_g = self.hi_law.sample(self.batch_size, self.data_rng, device=self.device)
        xl_d, cl_d = self.lo_law.sample(self.batch_size, self.data_rng, device=self.device)
        xl_g, cl_g = self.lo_law.sample(self.batch_size, self.data_rng, device=self.device)
        self._batch_sequence_sha256 = _chain_batch_hash(
            self._batch_sequence_sha256, ch_d[1].detach().cpu().numpy().tobytes()[:128]
        )
        if step_idx in self._probe_steps:
            with _ATenDispatchCounter() as c_hi:
                uh = self.hi_arm.step(xh_d, ch_d, xh_g, ch_g, gen_fn=lambda z, c, tr: self.hi_arm.call_gen(self.hi_arm.G, z, c[0], c[1], in_training_step=tr))
            with _ATenDispatchCounter() as c_lo:
                ul = self.lo_arm.step(xl_d, cl_d, xl_g, cl_g, gen_fn=lambda z, c, tr: self.lo_arm.call_gen(self.lo_arm.G, z, c[0], c[1], in_training_step=tr))
            if step_idx == 8 or self._early_ops_high == 0:
                self._early_ops_high = int(c_hi.count)
            self._last_ops_high = int(c_hi.count)
            self._last_ops_low = int(c_lo.count)
            if step_idx >= max(1, self.limit // 2):
                self._max_late_ops_high = max(self._max_late_ops_high, int(c_hi.count))
        else:
            uh = self.hi_arm.step(xh_d, ch_d, xh_g, ch_g, gen_fn=lambda z, c, tr: self.hi_arm.call_gen(self.hi_arm.G, z, c[0], c[1], in_training_step=tr))
            ul = self.lo_arm.step(xl_d, cl_d, xl_g, cl_g, gen_fn=lambda z, c, tr: self.lo_arm.call_gen(self.lo_arm.G, z, c[0], c[1], in_training_step=tr))
        return {"high_k": uh, "low_k": ul, "penalty_stats": uh.get("penalty_stats")}

    def observe(self, *, n: int, seed: int) -> dict[str, Any]:
        rng_c = torch.Generator(device="cpu").manual_seed(_seed_int("t9_ev_c", seed))
        rz_h = torch.Generator(device=self.device).manual_seed(_seed_int("t9_ev_zh", seed))
        rz_l = torch.Generator(device=self.device).manual_seed(_seed_int("t9_ev_zl", seed))
        _, (hc_c, hc_d) = self.hi_law.sample(int(n), rng_c, device=self.device)
        _, (lc_c, lc_d) = self.lo_law.sample(int(n), rng_c, device=self.device)
        wh, wl = self.hi_arm.G.training, self.lo_arm.G.training
        self.hi_arm.G.eval()
        self.lo_arm.G.eval()
        try:
            with torch.no_grad():
                gh = self.hi_arm.G(_sample_prior_eval(self.hi_arm.prior, int(n), rz_h), hc_c, hc_d)
                gl = self.lo_arm.G(_sample_prior_eval(self.lo_arm.prior, int(n), rz_l), lc_c, lc_d)
                shape_ok = (gh.ndim == 3 and tuple(gh.shape[1:]) == (3, 4) and gl.ndim == 3 and tuple(gl.shape[1:]) == (3, 4))
        finally:
            self.hi_arm.G.train(wh)
            self.lo_arm.G.train(wl)
        late_ref = max(self._max_late_ops_high, self._last_ops_high)
        late_early = float(late_ref) / float(self._early_ops_high) if self._early_ops_high > 0 else 1.0
        hi_over_lo = float(self._last_ops_high) / float(self._last_ops_low) if self._last_ops_low > 0 else 1.0
        return score_cap_3d_mixed_cond_stratum_scaling(
            gh, hc_c, hc_d, self.hi_law, gl, lc_c, lc_d, self.lo_law,
            late_to_early_op_ratio=late_early,
            high_over_low_op_ratio=hi_over_lo,
            output_shape_ok=shape_ok,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "hi_arm": self.hi_arm.state_dict(),
            "lo_arm": self.lo_arm.state_dict(),
            "early_ops_high": int(self._early_ops_high),
            "last_ops_high": int(self._last_ops_high),
            "last_ops_low": int(self._last_ops_low),
            "max_late_ops_high": int(self._max_late_ops_high),
            "data_rng": self.data_rng.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION or state.get("task_id") != self.task_id:
            raise ValueError(f"incompatible checkpoint for {self.task_id}")
        self.hi_arm.load_state_dict(state["hi_arm"])
        self.lo_arm.load_state_dict(state["lo_arm"])
        self._early_ops_high = int(state["early_ops_high"])
        self._last_ops_high = int(state["last_ops_high"])
        self._last_ops_low = int(state["last_ops_low"])
        self._max_late_ops_high = int(state["max_late_ops_high"])
        self.data_rng.set_state(state["data_rng"].clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


# ---------------------------------------------------------------------------
# Factory & Oracle / Destructive Scorer Controls (All 9 Tasks)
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
        raise ValueError(f"unknown sequence_3d task_id: {task_id!r}")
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
        "cap_3d_tensor_reshape_and_op_parity": _ReshapeParity3DFixture,
        "cap_3d_discrete_cond_diversity": _DiscreteCondDiversity3DFixture,
        "cap_3d_transformer_margin_saturation": _TransformerMarginSat3DFixture,
        "cap_3d_sparse_critic_revival": _SparseCriticRevival3DFixture,
        "cap_3d_discrete_thermal_settling": _DiscreteThermalSettling3DFixture,
        "cap_3d_seq_probe_efficiency": _SeqProbeEfficiency3DFixture,
        "cap_3d_small_strata_dispersion": _SmallStrataDispersion3DFixture,
        "cap_3d_mixed_cond_stratum_scaling": _MixedCondStratumScaling3DFixture,
        "seq3d_bytegan_transformer_stretch": _CompoundByteGAN3DStretchFixture,
    }
    with construction_rng(int(seed), dev):
        return builders[task_id](spec, recipe, dev, int(seed), limit, components)


def oracle_controls(seed: int = DEFAULT_SEED) -> dict[str, dict[str, Any]]:
    """Deterministic oracle PASS and destructive FAIL controls for all 9 scorers."""
    controls: dict[str, dict[str, Any]] = {}
    g = torch.Generator(device="cpu").manual_seed(_seed_int("oracle_controls", seed))
    cpu = torch.device("cpu")

    def _rec(name: str, res: dict[str, Any], expected: bool) -> None:
        controls[name] = {
            "expected_pass": bool(expected),
            "passed": bool(res["passed"]),
            "failed_bounds": list(res["failed_bounds"]),
        }

    # 1. cap_3d_tensor_reshape_and_op_parity
    law1 = _Subspace16Mode3DLaw(seed=seed)
    ora1 = law1.sample(512, g, device=cpu)
    _rec("t1_parity_oracle_pass", score_cap_3d_tensor_reshape_and_op_parity(ora1, ora1.reshape(512, 256), law1, slope_3d=0.4, slope_2d=0.4, output_shape_ok=True, seed=seed), True)
    _rec("t1_parity_diverged_slope_fail", score_cap_3d_tensor_reshape_and_op_parity(ora1, ora1.reshape(512, 256), law1, slope_3d=2.0, slope_2d=0.2, output_shape_ok=True, seed=seed), False)
    _rec("t1_parity_flat_shape_fail", score_cap_3d_tensor_reshape_and_op_parity(ora1, ora1.reshape(512, 256), law1, slope_3d=0.4, slope_2d=0.4, output_shape_ok=False, seed=seed), False)
    _rec("t1_parity_frozen_zero_fail", score_cap_3d_tensor_reshape_and_op_parity(torch.zeros_like(ora1), torch.zeros_like(ora1.reshape(512, 256)), law1, slope_3d=0.4, slope_2d=0.4, output_shape_ok=True, seed=seed), False)

    # 2. cap_3d_discrete_cond_diversity
    hc_l = _BimodalDiscrete3DLaw(num_classes=16, ctx_len=16, vocab_size=32, seed=seed)
    lc_l = _BimodalDiscrete3DLaw(num_classes=4, ctx_len=1, vocab_size=4, seed=seed + 1)
    _, hc_c = hc_l.sample(8, g, device=cpu)
    _, lc_c = lc_l.sample(8, g, device=cpu)
    hc_cls = hc_l.class_of(hc_c)
    lc_cls = lc_l.class_of(lc_c)
    signs = torch.where(torch.arange(16) < 8, 1.0, -1.0).view(1, 16, 1, 1)
    hc_ora = hc_l.mu[hc_cls].unsqueeze(1) + signs * hc_l.delta[hc_cls].unsqueeze(1)
    lc_ora = lc_l.mu[lc_cls].unsqueeze(1) + signs * lc_l.delta[lc_cls].unsqueeze(1)
    hc_mean_only = hc_l.mu[hc_cls].unsqueeze(1).expand(8, 16, 16, 16).clone()
    hc_single_branch = (hc_l.mu[hc_cls] + hc_l.delta[hc_cls]).unsqueeze(1).expand(8, 16, 16, 16).clone()
    _rec("t2_disc_div_oracle_pass", score_cap_3d_discrete_cond_diversity(hc_ora, hc_c, hc_l, lc_ora, lc_c, lc_l, hc_slope=0.3, output_shape_ok=True), True)
    _rec("t2_disc_div_mean_collapse_fail", score_cap_3d_discrete_cond_diversity(hc_mean_only, hc_c, hc_l, lc_ora, lc_c, lc_l, hc_slope=0.3, output_shape_ok=True), False)
    _rec("t2_disc_div_single_branch_fail", score_cap_3d_discrete_cond_diversity(hc_single_branch, hc_c, hc_l, lc_ora, lc_c, lc_l, hc_slope=0.3, output_shape_ok=True), False)

    # 3. cap_3d_transformer_margin_saturation
    hr_l = _BipolarMotif3DLaw(scale=1.0, sigma=0.15)
    ur_l = _BipolarMotif3DLaw(scale=1.0 / math.sqrt(512.0), sigma=0.15)
    hr_s = hr_l.sample(256, g, device=cpu)
    ur_s = ur_l.sample(256, g, device=cpu)
    ok_obs = {"margin_p95": 1.2, "logit_sat_frac": 0.0, "whitened_slope_med": 1.5, "whitened_slope_p95": 3.0, "logit_gauge_abs": 0.2}
    sat_obs = {"margin_p95": 14.5, "logit_sat_frac": 0.92, "whitened_slope_med": 12.0, "whitened_slope_p95": 18.0, "logit_gauge_abs": 0.2}
    dead_obs = {"margin_p95": 0.001, "logit_sat_frac": 0.0, "whitened_slope_med": 0.0005, "whitened_slope_p95": 0.002, "logit_gauge_abs": 0.0}
    _rec("t3_margin_oracle_pass", score_cap_3d_transformer_margin_saturation(hr_s, ur_s, hr_l, ur_l, hr_obs=ok_obs, ur_obs=ok_obs, output_shape_ok=True), True)
    _rec("t3_margin_saturated_fail", score_cap_3d_transformer_margin_saturation(hr_s, ur_s, hr_l, ur_l, hr_obs=sat_obs, ur_obs=ok_obs, output_shape_ok=True), False)
    _rec("t3_margin_dead_critic_fail", score_cap_3d_transformer_margin_saturation(hr_s, ur_s, hr_l, ur_l, hr_obs=dead_obs, ur_obs=ok_obs, output_shape_ok=True), False)

    # 4. cap_3d_sparse_critic_revival
    s01_l = _SparseOneHotSeqLaw(seq_len=36, vocab=128, pm1=False, num_classes=4, seed=seed)
    pm1_l = _SparseOneHotSeqLaw(seq_len=16, vocab=72, pm1=True, num_classes=4, seed=seed + 1)
    s01_x, s01_c = s01_l.sample(64, g, device=cpu, flatten=False)
    pm1_x, pm1_c = pm1_l.sample(64, g, device=cpu, flatten=True)
    s01_bg = torch.full_like(s01_x, 1.0 / 128.0)
    pm1_bg = torch.full_like(pm1_x, -1.0 + 2.0 / 72.0)
    _rec("t4_sparse_oracle_pass", score_cap_3d_sparse_critic_revival(s01_x, s01_c, s01_l, pm1_x, pm1_c, pm1_l, s01_slope=0.4, pm1_slope=0.4, output_shape_ok=True), True)
    _rec("t4_sparse_bg_mean_fail", score_cap_3d_sparse_critic_revival(s01_bg, s01_c, s01_l, pm1_bg, pm1_c, pm1_l, s01_slope=0.4, pm1_slope=0.4, output_shape_ok=True), False)
    _rec("t4_sparse_dead_critic_fail", score_cap_3d_sparse_critic_revival(s01_x, s01_c, s01_l, pm1_x, pm1_c, pm1_l, s01_slope=0.0, pm1_slope=0.4, output_shape_ok=True), False)

    # 5. cap_3d_discrete_thermal_settling
    th_lc = _GaussianSeq128Law(mode="lowcard", seed=seed)
    th_mt = _GaussianSeq128Law(mode="multitoken", seed=seed + 1)
    th_uc = _GaussianSeq128Law(mode="uncond", seed=seed + 2)
    xl, cl = th_lc.sample(512, g, device=cpu)
    xm, cm = th_mt.sample(512, g, device=cpu)
    xu, _ = th_uc.sample(512, g, device=cpu)
    assert cl is not None and cm is not None
    _rec("t5_thermal_oracle_pass", score_cap_3d_discrete_thermal_settling(xl, cl, th_lc, xm, cm, th_mt, xu, th_uc, lc_ptp=0.01, lc_jitter=0.002, mt_ptp=0.01, mt_jitter=0.002, uc_ptp=0.01, uc_jitter=0.002, output_shape_ok=True), True)
    _rec("t5_thermal_chatter_fail", score_cap_3d_discrete_thermal_settling(xl, cl, th_lc, xm, cm, th_mt, xu, th_uc, lc_ptp=0.12, lc_jitter=0.05, mt_ptp=0.14, mt_jitter=0.06, uc_ptp=0.01, uc_jitter=0.002, output_shape_ok=True), False)
    _rec("t5_thermal_frozen_wrong_mean_fail", score_cap_3d_discrete_thermal_settling(torch.zeros_like(xl), cl, th_lc, xm, cm, th_mt, xu, th_uc, lc_ptp=0.0, lc_jitter=0.0, mt_ptp=0.0, mt_jitter=0.0, uc_ptp=0.0, uc_jitter=0.0, output_shape_ok=True), False)

    # 6. cap_3d_seq_probe_efficiency
    pe_a = _Periodic4ModeSeqLaw(seq_len=48, feat_dim=8)
    pe_b = _Periodic4ModeSeqLaw(seq_len=48, feat_dim=24)
    xa, _ = pe_a.sample(256, g, device=cpu)
    xb, _ = pe_b.sample(256, g, device=cpu)
    _rec("t6_probe_oracle_pass", score_cap_3d_seq_probe_efficiency(xa, xb, pe_a, pe_b, a_ror_cos=0.97, a_ror_norm_ratio=1.0, a_d_fwds=8.0, b_d_fwds=8.0, output_shape_ok=True), True)
    _rec("t6_probe_cliff_slow_fail", score_cap_3d_seq_probe_efficiency(xa, xb, pe_a, pe_b, a_ror_cos=0.97, a_ror_norm_ratio=1.0, a_d_fwds=20.0, b_d_fwds=8.0, output_shape_ok=True), False)
    _rec("t6_probe_scaled_100x_ad_fail", score_cap_3d_seq_probe_efficiency(xa, xb, pe_a, pe_b, a_ror_cos=0.97, a_ror_norm_ratio=100.0, a_d_fwds=8.0, b_d_fwds=8.0, output_shape_ok=True), False)
    _rec("t6_probe_zero_ad_fail", score_cap_3d_seq_probe_efficiency(xa, xb, pe_a, pe_b, a_ror_cos=0.0, a_ror_norm_ratio=0.0, a_d_fwds=4.0, b_d_fwds=4.0, output_shape_ok=True), False)

    # 7. seq3d_bytegan_transformer_stretch
    c_law = _CompoundByteSeq3DLaw(num_classes=32, ctx_len=32, vocab_size=32, seed=seed)
    _, c_cond = c_law.sample(8, g, device=cpu)
    c_cls = c_law.class_of(c_cond)
    b_mask = (torch.arange(16) < 8).view(1, 16, 1, 1)
    c_ora = torch.where(b_mask, c_law.pos_seq[c_cls].unsqueeze(1), c_law.neg_seq[c_cls].unsqueeze(1))
    c_mean = c_law.mu[c_cls].unsqueeze(1).expand(8, 16, 32, 16).clone()
    _rec("t7_compound_oracle_pass", score_seq3d_bytegan_transformer_stretch(c_ora, c_cond, c_law, c_obs=ok_obs, late_jitter=0.005, d_fwds=8.0, output_shape_ok=True), True)
    _rec("t7_compound_mean_blur_fail", score_seq3d_bytegan_transformer_stretch(c_mean, c_cond, c_law, c_obs=ok_obs, late_jitter=0.005, d_fwds=8.0, output_shape_ok=True), False)
    _rec("t7_compound_saturated_fail", score_seq3d_bytegan_transformer_stretch(c_ora, c_cond, c_law, c_obs=sat_obs, late_jitter=0.005, d_fwds=8.0, output_shape_ok=True), False)

    # 8. cap_3d_small_strata_dispersion
    ss_l = _SmallStrata3DLaw(num_classes=16, seq_len=4, feat_dim=6, sigma=0.30, seed=seed)
    ss_sgn = torch.where(torch.arange(64) < 32, 1.0, -1.0).view(1, 64, 1)
    ss_eps = ss_l.sigma * torch.randn((16, 64, ss_l.dim), generator=g)
    ss_ora = (ss_l.mu.unsqueeze(1) + ss_sgn * ss_l.delta.unsqueeze(1) + ss_eps).reshape(16, 64, 4, 6)
    ss_mean = ss_l.mu.unsqueeze(1).expand(16, 64, ss_l.dim).reshape(16, 64, 4, 6).clone()
    ss_half = (ss_l.mu.unsqueeze(1) + 0.49 * (ss_sgn * ss_l.delta.unsqueeze(1) + ss_eps)).reshape(16, 64, 4, 6)
    ss_perm = torch.roll(ss_ora, shifts=1, dims=0)
    ss_one_br = (ss_l.mu.unsqueeze(1) + ss_l.delta.unsqueeze(1) + ss_eps).reshape(16, 64, 4, 6)
    _rec("t8_small_strata_oracle_pass", score_cap_3d_small_strata_dispersion(ss_ora, ss_l, output_shape_ok=True), True)
    _rec("t8_small_strata_mean_collapse_fail", score_cap_3d_small_strata_dispersion(ss_mean, ss_l, output_shape_ok=True), False)
    _rec("t8_small_strata_half_amp_fail", score_cap_3d_small_strata_dispersion(ss_half, ss_l, output_shape_ok=True), False)
    _rec("t8_small_strata_wrong_class_fail", score_cap_3d_small_strata_dispersion(ss_perm, ss_l, output_shape_ok=True), False)
    _rec("t8_small_strata_single_branch_fail", score_cap_3d_small_strata_dispersion(ss_one_br, ss_l, output_shape_ok=True), False)

    # 9. cap_3d_mixed_cond_stratum_scaling
    mx_h = _MixedCondStratum3DLaw(high_k=True, seed=seed)
    mx_l = _MixedCondStratum3DLaw(high_k=False, seed=seed)
    xh_o, (ch_c, ch_d) = mx_h.sample(256, g, device=cpu)
    xl_o, (cl_c, cl_d) = mx_l.sample(256, g, device=cpu)
    xh_no_cont = (mx_h.mu_cls[ch_d[:, 0]] + mx_h.sigma * torch.randn((256, 12), generator=g)).reshape(256, 3, 4)
    xh_no_disc = (ch_c @ mx_h.a_mat + mx_h.sigma * torch.randn((256, 12), generator=g)).reshape(256, 3, 4)
    _rec("t9_mixed_scaling_oracle_pass", score_cap_3d_mixed_cond_stratum_scaling(xh_o, ch_c, ch_d, mx_h, xl_o, cl_c, cl_d, mx_l, late_to_early_op_ratio=1.0, high_over_low_op_ratio=1.0, output_shape_ok=True), True)
    _rec("t9_mixed_scaling_ignore_cont_fail", score_cap_3d_mixed_cond_stratum_scaling(xh_no_cont, ch_c, ch_d, mx_h, xl_o, cl_c, cl_d, mx_l, late_to_early_op_ratio=1.0, high_over_low_op_ratio=1.0, output_shape_ok=True), False)
    _rec("t9_mixed_scaling_ignore_disc_fail", score_cap_3d_mixed_cond_stratum_scaling(xh_no_disc, ch_c, ch_d, mx_h, xl_o, cl_c, cl_d, mx_l, late_to_early_op_ratio=1.0, high_over_low_op_ratio=1.0, output_shape_ok=True), False)
    _rec("t9_mixed_scaling_op_blowup_fail", score_cap_3d_mixed_cond_stratum_scaling(xh_o, ch_c, ch_d, mx_h, xl_o, cl_c, cl_d, mx_l, late_to_early_op_ratio=25.0, high_over_low_op_ratio=12.0, output_shape_ok=True), False)
    return controls
