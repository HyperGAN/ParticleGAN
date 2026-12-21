"""Unified-v22 4-Law implementation package."""
from __future__ import annotations

from .atomic import (
    compute_discrete_atomic_gate,
    match_inverse_atomic_targets,
    split_joint_table_pair,
    update_atomic_ledger,
)
from .bank import (
    UnifiedV22CondFiberBank,
    sym_eigensplit_zero_eigh,
    validate_v22_bank_packet,
    zero_eigh_symmetric,
)
from .charts import (
    compute_chart_valley_gate,
    deconflicted_chart_routing,
    deterministic_spatial_pool2d,
    project_chart_features,
    project_transport_features,
    update_streaming_charts,
)
from .critic import (
    UnifiedV22CriticAdam,
    UnifiedV22StepRecord,
    _UnifiedV22ObserverStepRecord,
    _attach_unified_v22_critic_hook,
    _attach_unified_v22_generator_hook,
    _compute_critic_cap,
    _compute_critic_spatial_cap,
    _eval_v22_probe_forward,
    _is_2d_image_spatial,
    bind_unified_v22_record,
    record_unified_v22_generator_probe,
)
from .fibers import (
    bounded_radial_slope_ortho,
    compute_eb_cond_fiber_loss,
    continuous_bigan_fiber_loss,
    debiased_sinkhorn_symmetric,
    discrete_cond_fiber_energy_loss,
    unmasked_marginal_energy_loss,
    evaluate_eb_cond_fiber_stratum,
    fit_eb_pt_frame,
    fit_oos_radial_drift_hat,
    ring_ref_cov_match,
    same_class_ell_quantile,
    split_embedded_discrete_strata,
)
from .loss import (
    UnifiedV22CouplingLoss,
    UnifiedV22GANLoss,
    unified_v22_conditional_loss,
)
from .obs_metric import (
    compute_spatial_contrast_confidence,
    estimate_intrinsic_subspace,
    extract_masked_observation,
)
from .optimizer import (
    UnifiedV22Optimizer,
    collect_conv1d_layouts,
    collect_conv_layouts,
    collect_scalar_geometries,
)
from .penalty import (
    UnifiedV22CriticPenalty,
    _UnifiedV22PenaltyKernel,
)
from .prior import (
    UnifiedV22PriorRegularizer,
    should_use_unified_v22_pullback,
    unified_v22_pullback_step,
)

__all__ = [
    "UnifiedV22CondFiberBank",
    "UnifiedV22CouplingLoss",
    "UnifiedV22CriticAdam",
    "UnifiedV22CriticPenalty",
    "UnifiedV22GANLoss",
    "UnifiedV22Optimizer",
    "UnifiedV22PriorRegularizer",
    "UnifiedV22StepRecord",
    "_UnifiedV22ObserverStepRecord",
    "_UnifiedV22PenaltyKernel",
    "_attach_unified_v22_critic_hook",
    "_attach_unified_v22_generator_hook",
    "_compute_critic_cap",
    "_compute_critic_spatial_cap",
    "_eval_v22_probe_forward",
    "_is_2d_image_spatial",
    "bind_unified_v22_record",
    "bounded_radial_slope_ortho",
    "collect_conv1d_layouts",
    "collect_conv_layouts",
    "collect_scalar_geometries",
    "compute_chart_valley_gate",
    "compute_discrete_atomic_gate",
    "compute_eb_cond_fiber_loss",
    "compute_spatial_contrast_confidence",
    "continuous_bigan_fiber_loss",
    "debiased_sinkhorn_symmetric",
    "deconflicted_chart_routing",
    "deterministic_spatial_pool2d",
    "discrete_cond_fiber_energy_loss",
    "unmasked_marginal_energy_loss",
    "estimate_intrinsic_subspace",
    "evaluate_eb_cond_fiber_stratum",
    "extract_masked_observation",
    "fit_eb_pt_frame",
    "fit_oos_radial_drift_hat",
    "match_inverse_atomic_targets",
    "project_chart_features",
    "project_transport_features",
    "record_unified_v22_generator_probe",
    "ring_ref_cov_match",
    "same_class_ell_quantile",
    "should_use_unified_v22_pullback",
    "split_embedded_discrete_strata",
    "split_joint_table_pair",
    "unified_v22_conditional_loss",
    "unified_v22_pullback_step",
    "update_atomic_ledger",
    "sym_eigensplit_zero_eigh",
    "update_streaming_charts",
    "validate_v22_bank_packet",
    "zero_eigh_symmetric",
]
