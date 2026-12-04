"""Adversarial objectives on raw critic scores, independent of regularization."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ConditionalTransportInputs:
    """Explicit aligned ``(fake, real, context[, cond_disc])`` bundle for conditional transport."""

    fake: torch.Tensor
    real: torch.Tensor
    context: torch.Tensor
    cond_disc: Optional[torch.Tensor] = None


def unpack_conditional_transport_inputs(
    transport_inputs: Any,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Validate and unpack explicit conditional transport inputs.

    Accepts ``ConditionalTransportInputs``, a 3-tuple ``(fake, real, context)``,
    or a 4-tuple ``(fake, real, context, cond_disc)``.
    """
    if isinstance(transport_inputs, ConditionalTransportInputs):
        fake = transport_inputs.fake
        real = transport_inputs.real
        context = transport_inputs.context
        cond_disc = transport_inputs.cond_disc
    elif isinstance(transport_inputs, tuple):
        if len(transport_inputs) == 3:
            fake, real, context = transport_inputs
            cond_disc = None
        elif len(transport_inputs) == 4:
            fake, real, context, cond_disc = transport_inputs
        else:
            raise ValueError(
                f"transport_inputs tuple must have length 3 or 4, got {len(transport_inputs)}"
            )
    else:
        raise TypeError(
            "transport_inputs must be ConditionalTransportInputs or a 3-/4-tuple, "
            f"got {type(transport_inputs).__name__}"
        )

    for name, tensor in (("fake", fake), ("real", real), ("context", context)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"transport_inputs.{name} must be a torch.Tensor, got {type(tensor).__name__}")
        if not tensor.is_floating_point():
            raise ValueError(f"transport_inputs.{name} must be a floating-point tensor, got {tensor.dtype}")
        if tensor.ndim < 1 or tensor.shape[0] <= 0 or tensor.numel() <= 0:
            raise ValueError(
                f"transport_inputs.{name} must have ndim >= 1, shape[0] > 0, and numel() > 0; "
                f"got shape {tuple(tensor.shape)}"
            )

    if fake.shape != real.shape:
        raise ValueError(
            f"transport_inputs fake and real shapes must match, got {tuple(fake.shape)} and {tuple(real.shape)}"
        )
    if context.shape[0] != fake.shape[0]:
        raise ValueError(
            f"transport_inputs context batch size ({context.shape[0]}) must match fake/real ({fake.shape[0]})"
        )
    if fake.device != real.device or fake.device != context.device:
        raise ValueError(
            "transport_inputs tensors must share a device, "
            f"got fake={fake.device}, real={real.device}, context={context.device}"
        )

    if cond_disc is not None:
        if not isinstance(cond_disc, torch.Tensor):
            raise TypeError(
                f"transport_inputs.cond_disc must be a torch.Tensor or None, got {type(cond_disc).__name__}"
            )
        if cond_disc.is_floating_point() or cond_disc.is_complex():
            raise ValueError(
                f"transport_inputs.cond_disc must be an integer or bool tensor, got {cond_disc.dtype}"
            )
        if cond_disc.ndim < 1 or cond_disc.shape[0] != fake.shape[0] or cond_disc.numel() <= 0:
            raise ValueError(
                f"transport_inputs.cond_disc must have ndim >= 1, shape[0] == {fake.shape[0]}, and numel() > 0; "
                f"got shape {tuple(cond_disc.shape)}"
            )
        if cond_disc.device != fake.device:
            raise ValueError(
                f"transport_inputs.cond_disc device ({cond_disc.device}) must match fake device ({fake.device})"
            )

    return fake, real, context, cond_disc


class GANLoss:
    """A scalar GAN objective, built by ``recipe.make_loss()``.

    ``relativistic`` preserves the paired logistic RpGAN objective. The other
    objectives are ``non_saturating`` logistic, ``hinge``, ``wasserstein`` and
    ``least_squares`` (real/fake targets 1/0, generator target 1, half factors).
    Both methods return losses to minimize and preserve input gradient paths;
    the caller owns detaching scores and choosing a critic regularizer.
    """

    LOSSES = ("relativistic", "non_saturating", "hinge", "wasserstein", "least_squares")

    def __init__(self, loss="relativistic", *, labels=(0.0, 1.0, 1.0)):
        if loss not in self.LOSSES:
            raise ValueError(f"unknown adversarial loss {loss!r}; choose {', '.join(self.LOSSES)}")
        self.loss = loss
        if (not isinstance(labels, (list, tuple)) or len(labels) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in labels)):
            raise ValueError("least-squares labels must be three finite numbers (fake, real, generator)")
        self.labels = tuple(float(v) for v in labels)
        if loss != "least_squares" and self.labels != (0.0, 1.0, 1.0):
            raise ValueError("nondefault loss labels require least_squares")

    def d_loss(self, real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        """Critic loss (minimized)."""
        if self.loss == "relativistic":
            return F.softplus(-(real_logits - fake_logits)).mean()
        if self.loss == "non_saturating":
            return F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()
        if self.loss == "hinge":
            return F.relu(1 - real_logits).mean() + F.relu(1 + fake_logits).mean()
        if self.loss == "wasserstein":
            return fake_logits.mean() - real_logits.mean()
        a, b, _ = self.labels
        return .5 * ((real_logits - b).square().mean() + (fake_logits - a).square().mean())

    def g_loss(
        self,
        fake_logits: torch.Tensor,
        real_logits: torch.Tensor = None,
        *,
        transport_inputs: Any = None,
    ) -> torch.Tensor:
        """Generator loss; only ``relativistic`` requires real scores."""
        if transport_inputs is not None:
            raise ValueError(f"{type(self).__name__}.g_loss does not support explicit transport_inputs")
        if self.loss == "relativistic":
            if real_logits is None:
                raise ValueError("RpGAN requires real_logits in g_loss")
            return F.softplus(-(fake_logits - real_logits)).mean()
        if self.loss == "non_saturating":
            return F.softplus(-fake_logits).mean()
        if self.loss in ("hinge", "wasserstein"):
            return -fake_logits.mean()
        return .5 * (fake_logits - self.labels[2]).square().mean()

    def joint_g_loss(self, fake_logits: torch.Tensor, real_logits: torch.Tensor) -> torch.Tensor:
        """Generator/encoder loss for a joint BiGAN critic.

        Both scores have trainable inputs: fake pairs ``(G(z), z)`` must look
        real, while encoded real pairs ``(x, E(x))`` must look fake. Scalar
        GANs use ``g_loss`` instead. The paired default is exactly its original
        expression; unpaired losses add the reversed-label real-stream term.
        """
        if real_logits is None:
            raise ValueError("joint_g_loss requires real_logits for the encoder stream")
        if self.loss == "relativistic":
            return GANLoss.g_loss(self, fake_logits, real_logits)
        if self.loss == "non_saturating":
            return GANLoss.g_loss(self, fake_logits) + F.softplus(real_logits).mean()
        if self.loss in ("hinge", "wasserstein"):
            return GANLoss.g_loss(self, fake_logits) + real_logits.mean()
        return GANLoss.g_loss(self, fake_logits) + .5 * (real_logits - self.labels[0]).square().mean()


__all__ = [
    "ConditionalTransportInputs",
    "GANLoss",
    "unpack_conditional_transport_inputs",
]
