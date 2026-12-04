"""Unified-v17 4-Law implementation package."""
from __future__ import annotations

from .atomic import (
    compute_discrete_atomic_gate,
    match_inverse_atomic_targets,
    split_joint_table_pair,
    update_atomic_ledger,
)
from .bank import (
    UnifiedV17CondFiberBank,
    sym_eigensplit_zero_eigh,
    validate_v17_bank_packet,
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
    UnifiedV17CriticAdam,
    UnifiedV17StepRecord,
    _UnifiedV17ObserverStepRecord,
    _attach_unified_v17_critic_hook,
    _attach_unified_v17_generator_hook,
    _eval_v17_probe_forward,
    bind_unified_v17_record,
    record_unified_v17_generator_probe,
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
    UnifiedV17CouplingLoss,
    UnifiedV17GANLoss,
    unified_v17_conditional_loss,
)
from .obs_metric import (
    compute_spatial_contrast_confidence,
    estimate_intrinsic_subspace,
    extract_masked_observation,
)
from .optimizer import (
    UnifiedV17Optimizer,
    collect_conv_layouts,
    collect_scalar_geometries,
)
from .penalty import (
    UnifiedV17CriticPenalty,
    _UnifiedV17PenaltyKernel,
)
from .prior import (
    UnifiedV17PriorRegularizer,
    should_use_unified_v17_pullback,
    unified_v17_pullback_step,
)

__all__ = [
    "UnifiedV17CondFiberBank",
    "UnifiedV17CouplingLoss",
    "UnifiedV17CriticAdam",
    "UnifiedV17CriticPenalty",
    "UnifiedV17GANLoss",
    "UnifiedV17Optimizer",
    "UnifiedV17PriorRegularizer",
    "UnifiedV17StepRecord",
    "_UnifiedV17ObserverStepRecord",
    "_UnifiedV17PenaltyKernel",
    "_attach_unified_v17_critic_hook",
    "_attach_unified_v17_generator_hook",
    "_eval_v17_probe_forward",
    "bind_unified_v17_record",
    "bounded_radial_slope_ortho",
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
    "estimate_intrinsic_subspace",
    "evaluate_eb_cond_fiber_stratum",
    "extract_masked_observation",
    "fit_eb_pt_frame",
    "fit_oos_radial_drift_hat",
    "match_inverse_atomic_targets",
    "project_chart_features",
    "project_transport_features",
    "record_unified_v17_generator_probe",
    "ring_ref_cov_match",
    "same_class_ell_quantile",
    "should_use_unified_v17_pullback",
    "split_embedded_discrete_strata",
    "split_joint_table_pair",
    "unified_v17_conditional_loss",
    "unified_v17_pullback_step",
    "update_atomic_ledger",
    "sym_eigensplit_zero_eigh",
    "update_streaming_charts",
    "validate_v17_bank_packet",
    "zero_eigh_symmetric",
]
