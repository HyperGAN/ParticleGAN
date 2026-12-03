"""WFR-Core L2 GANLoss adapter (RpGAN + unified WFRCoreTransport dispatch)."""

from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F

from ..gan_loss import GANLoss
from .core_math import check_scalar
from .state import CaptureRef, WFRCoreState, extract_masked_observation, format_logits_2d, lookup_wfr_capture
from .transport import WFRCoreTransport

def _tensors_equal(a: Tensor | None, b: Tensor | None) -> bool:
    if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(torch.equal(a.detach(), b.detach()))
def _split_cond_parts(fake_parts, real_parts):
    if not fake_parts or not real_parts or len(fake_parts) != len(real_parts) or len(fake_parts) < 2:
        return None, None, None
    if fake_parts[0].shape[0] != real_parts[0].shape[0]:
        return None, None, None
    sf, sr, ctx = [], [], []
    for pf, pr in zip(fake_parts, real_parts):
        if not pf.requires_grad and _tensors_equal(pf, pr):
            ctx.append(pf.detach())
        else:
            sf.append(pf)
            sr.append(pr)
    if not ctx or not sf:
        return None, None, None
    xf = sf[0] if len(sf) == 1 else torch.cat(sf, dim=-1)
    xr = sr[0] if len(sr) == 1 else torch.cat(sr, dim=-1)
    c = ctx[0] if len(ctx) == 1 else torch.cat(ctx, dim=-1)
    return (xf, xr, c) if xf.shape == xr.shape else (None, None, None)
def _can_update(record: WFRCoreState | None) -> bool:
    in_probe = getattr(record, "_in_probe", False) or getattr(record, "_in_protected_probe", False)
    return torch.is_grad_enabled() and not in_probe

def _try_push_cont(fake_entry, real_entry, record: WFRCoreState) -> bool:
    if not real_entry.has_cont_cond or fake_entry is None:
        return False
    _, xr_c, ctx_c = _split_cond_parts(fake_entry.parts, real_entry.parts)
    if xr_c is None or ctx_c is None:
        return False
    xr_f = xr_c.detach().float().reshape(xr_c.shape[0], -1)
    if xr_f.shape[1] <= 64:
        record.push_reservoir(xr_f, cond=ctx_c)
    return True

class WFRCoreGANLoss(GANLoss):
    """Unified Relativistic Paired GAN loss + WFRCoreTransport adapter."""
    def __init__(self, loss="relativistic", *, labels=(0.0, 1.0, 1.0), weight=0.35, chart_weight=0.25, record=None):
        super().__init__(loss, labels=labels)
        self.record: WFRCoreState | None = record
        self.transport = WFRCoreTransport(weight=check_scalar(weight, "weight", lo=0.0), chart_weight=chart_weight)
        self.last_metrics: dict[str, float] = {}
    def _resolve_pair(self, fake_logits: Tensor, real_logits: Tensor):
        fe = lookup_wfr_capture(fake_logits, self.record)
        rec = fe.record if (fe is not None and fe.record is not None) else self.record
        re = lookup_wfr_capture(real_logits, rec)
        rec = re.record if (rec is None and re is not None) else rec
        re = rec._last_real_ref if (re is None and rec is not None) else re
        return fe, re, rec
    def _push_real(self, fake_entry, real_entry, record: WFRCoreState | None) -> None:
        if real_entry is None or record is None or not _can_update(record):
            return
        pts = None if real_entry.parts is None else tuple(p.detach() for p in real_entry.parts)
        cond_d = None if real_entry.cond is None else real_entry.cond.detach()
        record._last_real_ref = CaptureRef(real_entry.x_in.detach(), cond_d, None, real_entry.has_cont_cond, pts)
        xo, mo = extract_masked_observation(real_entry.x_in, real_entry.parts)
        if xo is not None and mo is not None:
            record.push_reservoir(xo, mask=mo)
            return
        if _try_push_cont(fake_entry, real_entry, record):
            return
        flat = real_entry.x_in.detach().float().reshape(real_entry.x_in.shape[0], -1)
        if flat.shape[1] <= 64:
            record.push_reservoir(flat, cond=real_entry.cond)
    def d_loss(self, real_logits: Tensor, fake_logits: Tensor) -> Tensor:
        base = super().d_loss(real_logits, fake_logits)
        fake_entry, real_entry, rec = self._resolve_pair(fake_logits, real_logits)
        self._push_real(fake_entry, real_entry, rec)
        return base
    def _extra_transport(self, fake_logits: Tensor, fe, re, rec: WFRCoreState | None) -> Tensor:
        if fe is None or re is None or self.transport.weight == 0.0:
            return fake_logits.new_zeros(())
        xf_o, mf = extract_masked_observation(fe.x_in, fe.parts)
        xr_o, mr = extract_masked_observation(re.x_in, re.parts)
        if xf_o is not None and xr_o is not None and mf is not None and mr is not None:
            return self.transport.masked_transport(xf_o, mf, xr_o, mr, record=rec)
        if fe.has_cont_cond or re.has_cont_cond:
            xf, xr, ctx = _split_cond_parts(fe.parts, re.parts)
            if xf is not None and xr is not None and ctx is not None:
                return self.transport.conditional_transport(xf, xr, ctx, ctx, is_discrete=False, record=rec)
        if fe.cond is not None and re.cond is not None:
            return self.transport.conditional_transport(
                fe.x_in, re.x_in, fe.cond, re.cond, is_discrete=True, record=rec
            )
        return self.transport.vector_transport(fe.x_in, re.x_in, fake_logits, record=rec)
    def _rel_g_loss(self, fake_logits: Tensor, real_logits: Tensor, *, detach_real: bool) -> Tensor:
        if self.loss == "relativistic" and fake_logits.shape[0] == real_logits.shape[0]:
            pf = format_logits_2d(fake_logits, fake_logits.shape[0]).float().mean(dim=1)
            r_src = real_logits.detach() if detach_real else real_logits
            diff = pf - format_logits_2d(r_src, real_logits.shape[0]).float().mean(dim=1)
            return F.softplus(-diff / torch.hypot(diff.new_ones(()), diff.detach().std(unbiased=False))).mean()
        r_in = real_logits.detach() if (detach_real and self.loss == "relativistic") else real_logits
        return super().g_loss(fake_logits, r_in)
    def g_loss(self, fake_logits: Tensor, real_logits: Tensor | None = None) -> Tensor:
        if real_logits is None:
            return super().g_loss(fake_logits, None)
        fe, re, rec = self._resolve_pair(fake_logits, real_logits)
        base = self._rel_g_loss(fake_logits, real_logits, detach_real=True)
        return base + self._extra_transport(fake_logits, fe, re, rec)
    def joint_g_loss(self, fake_logits: Tensor, real_logits: Tensor) -> Tensor:
        if not fake_logits.requires_grad or not real_logits.requires_grad:
            raise ValueError("joint_g_loss requires grads on both fake_logits and real_logits")
        base = (self._rel_g_loss(fake_logits, real_logits, detach_real=False) if self.loss == "relativistic"
                else super().joint_g_loss(fake_logits, real_logits))
        fe, re, rec = self._resolve_pair(fake_logits, real_logits)
        if fe is None or re is None or self.transport.weight == 0.0:
            return base
        return base + self.transport.joint_bigan_transport(fe.x_in, re.x_in, fake_logits, record=rec)

__all__ = ["WFRCoreGANLoss"]
