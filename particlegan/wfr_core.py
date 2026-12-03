"""Public facade for the minimal first-principles WFR-Core formulation."""

from ._wfr_core import (
    FORMULATION_ID,
    RESERVOIR_CAP,
    SCHEMA_VERSION,
    WFRCoreCriticPenalty,
    WFRCoreGANLoss,
    WFRCoreOptimizer,
    WFRCorePenaltyKernel,
    WFRCoreState,
    WFRCoreTransport,
    attach_wfr_critic_hook,
    bind_wfr_core_record,
    extract_masked_observation,
    get_wfr_core_record,
)

__all__ = [
    "FORMULATION_ID",
    "RESERVOIR_CAP",
    "SCHEMA_VERSION",
    "WFRCoreCriticPenalty",
    "WFRCoreGANLoss",
    "WFRCoreOptimizer",
    "WFRCorePenaltyKernel",
    "WFRCoreState",
    "WFRCoreTransport",
    "attach_wfr_critic_hook",
    "bind_wfr_core_record",
    "extract_masked_observation",
    "get_wfr_core_record",
]
