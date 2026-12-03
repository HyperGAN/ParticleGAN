"""WFR-Core minimal first-principles Wasserstein-Fisher-Rao trainer core (<= 1,500 LOC)."""

from .core_math import (
    co_observed_sq_dist, fit_cholesky_whitener, fp32_quintic_polar_2d,
    me_log2_rms, safe_sq_cdist, solve_nonascent_multipliers,
)
from .loss import WFRCoreGANLoss
from .optimizer import WFRCoreOptimizer
from .potential import WFRCoreCriticPenalty, WFRCorePenaltyKernel
from .state import (
    FORMULATION_ID, RESERVOIR_CAP, SCHEMA_VERSION, WFRCoreState, attach_wfr_critic_hook,
    bind_wfr_core_record, extract_masked_observation, get_wfr_core_record,
    override_wfr_capture_input, wfr_g_step_context, wfr_source_context,
)
from .transport import WFRCoreTransport

__all__ = [
    "FORMULATION_ID", "RESERVOIR_CAP", "SCHEMA_VERSION", "WFRCoreCriticPenalty", "WFRCoreGANLoss",
    "WFRCoreOptimizer", "WFRCorePenaltyKernel", "WFRCoreState", "WFRCoreTransport",
    "attach_wfr_critic_hook", "bind_wfr_core_record", "co_observed_sq_dist",
    "extract_masked_observation", "fit_cholesky_whitener", "fp32_quintic_polar_2d",
    "get_wfr_core_record", "me_log2_rms", "override_wfr_capture_input", "safe_sq_cdist",
    "solve_nonascent_multipliers", "wfr_g_step_context", "wfr_source_context",
]
