"""Unified-v16 4-Law implementation package."""
from __future__ import annotations

from .atomic import (
    compute_discrete_atomic_gate,
    match_inverse_atomic_targets,
    split_joint_table_pair,
    update_atomic_ledger,
)
from .bank import (
    UnifiedV16CondFiberBank,
    sym_eigensplit_zero_eigh,
    validate_v16_bank_packet,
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
    UnifiedV16CriticAdam,
    UnifiedV16StepRecord,
    _UnifiedV16ObserverStepRecord,
    _attach_unified_v16_critic_hook,
    _attach_unified_v16_generator_hook,
    _eval_v16_probe_forward,
    bind_unified_v16_record,
    record_unified_v16_generator_probe,
)
from .fibers import (
    bounded_radial_slope_ortho,
    compute_eb_cond_fiber_loss,
    continuous_bigan_fiber_loss,
    debiased_sinkhorn_symmetric,
    discrete_cond_fiber_energy_loss,
    evaluate_eb_cond_fiber_stratum,
    fit_eb_pt_frame,
    fit_oos_radial_drift_hat,
    ring_ref_cov_match,
    same_class_ell_quantile,
    split_embedded_discrete_strata,
)
from .loss import (
    UnifiedV16CouplingLoss,
    UnifiedV16GANLoss,
    unified_v16_conditional_loss,
)
from .obs_metric import (
    compute_spatial_contrast_confidence,
    estimate_intrinsic_subspace,
    extract_masked_observation,
)
from .optimizer import (
    UnifiedV16Optimizer,
    collect_conv_layouts,
)
from .penalty import (
    UnifiedV16CriticPenalty,
    _UnifiedV16PenaltyKernel,
)
from .prior import (
    UnifiedV16PriorRegularizer,
    should_use_unified_v16_pullback,
    unified_v16_pullback_step,
)

__all__ = [
    "UnifiedV16CondFiberBank",
    "UnifiedV16CouplingLoss",
    "UnifiedV16CriticAdam",
    "UnifiedV16CriticPenalty",
    "UnifiedV16GANLoss",
    "UnifiedV16Optimizer",
    "UnifiedV16PriorRegularizer",
    "UnifiedV16StepRecord",
    "_UnifiedV16ObserverStepRecord",
    "_UnifiedV16PenaltyKernel",
    "_attach_unified_v16_critic_hook",
    "_attach_unified_v16_generator_hook",
    "_eval_v16_probe_forward",
    "bind_unified_v16_record",
    "bounded_radial_slope_ortho",
    "collect_conv_layouts",
    "compute_chart_valley_gate",
    "compute_discrete_atomic_gate",
    "compute_eb_cond_fiber_loss",
    "compute_spatial_contrast_confidence",
    "continuous_bigan_fiber_loss",
    "debiased_sinkhorn_symmetric",
    "deconflicted_chart_routing",
    "deterministic_spatial_pool2d",
    "discrete_cond_fiber_energy_loss",
    "estimate_intrinsic_subspace",
    "evaluate_eb_cond_fiber_stratum",
    "extract_masked_observation",
    "fit_eb_pt_frame",
    "fit_oos_radial_drift_hat",
    "match_inverse_atomic_targets",
    "project_chart_features",
    "project_transport_features",
    "record_unified_v16_generator_probe",
    "ring_ref_cov_match",
    "same_class_ell_quantile",
    "should_use_unified_v16_pullback",
    "split_embedded_discrete_strata",
    "split_joint_table_pair",
    "unified_v16_conditional_loss",
    "unified_v16_pullback_step",
    "update_atomic_ledger",
    "sym_eigensplit_zero_eigh",
    "update_streaming_charts",
    "validate_v16_bank_packet",
    "zero_eigh_symmetric",
]
