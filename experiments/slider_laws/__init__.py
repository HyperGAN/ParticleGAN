"""Isolated end-to-end Law verification suite for PR #748 (`unified_v20` slider coverage gaps).

Implements 6 isolated end-to-end training experiments (plus a combined slider-shape
integration test) executing unmodified stock ``unified_v20`` through the public
ParticleGAN API under protocol seed 0, isolated checkpointed ``NamedStreams``,
exact GPU ``bf16_channels_last`` parity, oracle/destructive scorer controls, and
explicit falsification criteria.
"""
from __future__ import annotations

from .common import PROTOCOL_SEED, SCHEMA_VERSION

__all__ = ["PROTOCOL_SEED", "SCHEMA_VERSION"]
