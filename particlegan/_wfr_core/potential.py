"""WFR-Core L1 Law-2 potential regularizer (data-chord fwAD + exact MATH-SDPA RoR)."""

from __future__ import annotations

from contextlib import contextmanager
import math

import torch
from torch import Tensor, nn
import torch.autograd.forward_ad as fwAD

from .core_math import PHI1, check_scalar, weyl_rademacher
from .state import WFRCoreState, attach_wfr_critic_hook, first_tensor_output, format_logits_2d

@contextmanager
def _math_sdpa_ctx():
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        yield
        return
    with sdpa_kernel(SDPBackend.MATH):
        yield
def _bn_dual_bf16_hook(_m, _i, out):
    if isinstance(out, Tensor):
        p, t = fwAD.unpack_dual(out)
        if t is not None and (p.dtype != torch.bfloat16 or t.dtype != torch.bfloat16):
            return fwAD.make_dual(p.to(torch.bfloat16), t.to(torch.bfloat16))
    return out
def _is_bf16_dual(x: Tensor, mod: nn.Module | None) -> bool:
    ac = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
    return bool(x.is_cuda and (ac or getattr(mod, "bf16", False) or getattr(mod, "_wfr_core_bf16_autocast", False)))
@contextmanager
def _penalty_eval_ctx(critic_mod: nn.Module | None, record: WFRCoreState, *, bf16_dual: bool = False):
    prev_pen = record._in_penalty
    record._in_penalty = True
    bn_saved, hooks = [], []
    for mod in (() if critic_mod is None else critic_mod.modules()):
        is_bn = isinstance(mod, nn.modules.batchnorm._BatchNorm)
        if is_bn:
            bn_saved.append((mod, mod.training))
            mod.eval()
        if bf16_dual and (is_bn or isinstance(mod, nn.modules.instancenorm._InstanceNorm)):
            hooks.append(mod.register_forward_hook(_bn_dual_bf16_hook))
    try:
        yield
    finally:
        record._in_penalty = prev_pen
        for h in hooks:
            h.remove()
        for mod, was_train in bn_saved:
            mod.training = was_train
def _cyclic_slice(tensor: Tensor, total: int, start: int, count: int) -> Tensor:
    if count >= total:
        return tensor
    end = start + count
    return tensor[start:end] if end <= total else torch.cat((tensor[start:], tensor[: end - total]), dim=0)
def _slice_extra(args, kwargs, total: int, start: int, count: int):
    if count >= total or (not args and not kwargs):
        return args, kwargs
    def _slice_one(val):
        ok = isinstance(val, Tensor) and val.ndim >= 1 and val.shape[0] == total
        return _cyclic_slice(val, total, start, count) if ok else val
    return tuple(_slice_one(a) for a in args), {k: _slice_one(v) for k, v in kwargs.items()}
def _data_iso_var(x_real: Tensor) -> Tensor:
    flat = x_real.detach().float().reshape(x_real.shape[0], -1)
    sq = flat.square().mean().clamp_min(1e-24)
    sq = torch.where(torch.isfinite(sq), sq, flat.new_ones(()))
    if flat.shape[0] >= 2:
        var = flat.var(dim=0, unbiased=False).mean()
        return torch.where(torch.isfinite(var) & (var > 1e-24), var, sq)
    return sq
def _chord_iso_probes(x_real: Tensor, x_fake: Tensor, s_iso: Tensor, chord_mix: float, phase: float):
    br, bf = x_real.shape[0], x_fake.shape[0]
    w_c, w_i = math.sqrt(chord_mix) / math.sqrt(2.0), math.sqrt(max(0.0, 1.0 - chord_mix))
    shift = 1 + (int(phase * max(1, br - 1)) % max(1, br - 1)) if br > 1 else 0
    perm = (torch.arange(br, device=x_real.device) + shift) % max(1, br)
    chords = x_real.detach() - x_real.detach()[perm]
    chords_f = chords[:bf] if bf <= br else chords[torch.arange(bf, device=x_real.device) % br]
    sc = s_iso.to(device=x_real.device, dtype=x_real.dtype)
    if x_real.shape == x_fake.shape and x_real.dtype == x_fake.dtype:
        sh = (br + bf, *x_real.shape[1:])
        xi_all = weyl_rademacher(sh, phase=phase, salt=11, device=x_real.device, dtype=x_real.dtype)
        return w_c * chords + (w_i * sc) * xi_all[:br], w_c * chords_f + (w_i * sc) * xi_all[br:]
    xi_r = weyl_rademacher(tuple(x_real.shape), phase=phase, salt=11, device=x_real.device, dtype=x_real.dtype)
    xi_f = weyl_rademacher(tuple(x_fake.shape), phase=phase, salt=29, device=x_fake.device, dtype=x_fake.dtype)
    return w_c * chords + (w_i * sc) * xi_r, w_c * chords_f.to(x_fake.dtype) + (w_i * sc.to(x_fake.dtype)) * xi_f
def _fwad_slope(live, x: Tensor, v: Tensor, args, kwargs, *, bf16: bool = False) -> tuple[Tensor, Tensor]:
    xd = x.detach().to(torch.bfloat16) if bf16 else x.detach()
    vd = v.detach().to(xd.dtype)
    with fwAD.dual_level():
        primal, tangent = fwAD.unpack_dual(live(fwAD.make_dual(xd, vd), *args, **kwargs))
    p2 = format_logits_2d(primal, x.shape[0]).float().mean(dim=1)
    if tangent is None:
        return p2, p2.new_zeros(x.shape[0])
    return p2, format_logits_2d(tangent, x.shape[0]).float().mean(dim=1).square()
@torch.no_grad()
def _data_eff_var(x_real: Tensor, s_iso_sq: Tensor) -> Tensor:
    xc = x_real.detach().float().reshape(x_real.shape[0], -1)
    xc = xc - xc.mean(dim=0, keepdim=True)
    peak = xc.abs().amax().clamp_min(1e-30)
    xs = xc / peak
    gram = (torch.matmul(xs.T, xs) if xs.shape[1] <= xs.shape[0] else torch.matmul(xs, xs.T)).double()
    gram = gram / float(max(1, x_real.shape[0]))
    tr = gram.diagonal().sum()
    s_eff = (gram.square().sum() / tr.clamp_min(1e-30)) * peak.double().square()
    return torch.where(tr > 1e-30, s_eff, s_iso_sq.double()).float()
def _ror_slope(live, x: Tensor, scale_sq: Tensor, args, kwargs) -> tuple[Tensor, Tensor]:
    with _math_sdpa_ctx():
        xg = x.detach().requires_grad_(True)
        logits = format_logits_2d(live(xg, *args, **kwargs), xg.shape[0]).float().mean(dim=1)
        grad_x = torch.autograd.grad(logits.sum(), xg, create_graph=True, retain_graph=True)[0]
    sq_norm = grad_x.float().reshape(xg.shape[0], -1).square().sum(dim=1)
    return logits, sq_norm * scale_sq.to(sq_norm.device, sq_norm.dtype)

class WFRCorePenaltyKernel:
    """Scale-equivariant R1/R2 + zero-mean logit gauge kernel (zero EMA hinge / zero secants)."""
    def __init__(self, *, record=None, coeff=1.0, kappa=1.0, gamma_gauge=0.1, chord_mix=0.9):
        self.record = WFRCoreState() if record is None else record
        self.coeff = check_scalar(coeff, "coeff", lo=0.0)
        self.kappa = check_scalar(kappa, "kappa", lo=0.0, strict_lo=True)
        self.gamma_gauge = check_scalar(gamma_gauge, "gamma_gauge", lo=0.0)
        self.chord_mix = check_scalar(chord_mix, "chord_mix", lo=0.0, hi=1.0)
        self._fwad_unsupported: set[int] = set()
    def _subbatch(self, x_real: Tensor, x_fake: Tensor, args, kwargs, phase: float):
        br, bf = x_real.shape[0], x_fake.shape[0]
        b_min, dim = min(br, bf), max(1, x_real[0].numel())
        b_reg = min(b_min, 256) if dim <= 256 else min(b_min, max(2, min(max(8, b_min // 4), 131_072 // dim)))
        sr = int(phase * br) % br if b_reg < br else 0
        sf = int(((phase + 0.5) % 1.0) * bf) % bf if b_reg < bf else 0
        xr, xf = _cyclic_slice(x_real.detach(), br, sr, b_reg), _cyclic_slice(x_fake.detach(), bf, sf, b_reg)
        ar, kwr = _slice_extra(args, kwargs, br, sr, b_reg)
        af, kwf = _slice_extra(args, kwargs, bf, sf, b_reg)
        return xr, xf, ar, kwr, af, kwf, b_reg
    def _run_regime(self, live, xr, xf, ar, kwr, af, kwf, s_iso_sq, phase, use_ror, bf16):
        s_eff_sq = _data_eff_var(xr, s_iso_sq)
        if use_ror:
            dr, sqr = _ror_slope(live, xr, s_eff_sq, ar, kwr)
            df, sqf = _ror_slope(live, xf, s_eff_sq, af, kwf)
            return dr, df, sqr, sqf
        s_frob = (s_iso_sq.double().clamp_min(1e-30).sqrt() * s_eff_sq.double().clamp_min(1e-30).sqrt()).sqrt().float()
        vr, vf = _chord_iso_probes(xr, xf, s_frob, self.chord_mix, phase)
        if not ar and not kwr and not af and not kwf and xr.shape == xf.shape:
            br = xr.shape[0]
            dc, sqc = _fwad_slope(live, torch.cat((xr, xf), dim=0), torch.cat((vr, vf), dim=0), (), {}, bf16=bf16)
            return dc[:br], dc[br:], sqc[:br], sqc[br:]
        dr, sqr = _fwad_slope(live, xr, vr, ar, kwr, bf16=bf16)
        df, sqf = _fwad_slope(live, xf, vf, af, kwf, bf16=bf16)
        return dr, df, sqr, sqf
    def penalty(self, live, x_real: Tensor, x_fake: Tensor, *args, collect_stats=False, critic_module=None, **kwargs):
        if self.coeff == 0.0:
            return x_real.new_zeros(()), ({"applied": False, "pen": 0.0} if collect_stats else {})
        self.record.calls += 1
        phase = self.record.chord_phase
        self.record.chord_phase = (phase + PHI1) % 1.0
        mod = critic_module if isinstance(critic_module, nn.Module) else (live if isinstance(live, nn.Module) else None)
        cid, s_iso_sq, bf16 = id(live if mod is None else mod), _data_iso_var(x_real), _is_bf16_dual(x_real, mod)
        xr, xf, ar, kwr, af, kwf, b_reg = self._subbatch(x_real, x_fake, args, kwargs, phase)
        use_ror = cid in self._fwad_unsupported
        if not use_ror:
            try:
                with _penalty_eval_ctx(mod, self.record, bf16_dual=bf16):
                    dr, df, sqr, sqf = self._run_regime(live, xr, xf, ar, kwr, af, kwf, s_iso_sq, phase, False, bf16)
            except (NotImplementedError, RuntimeError, TypeError):
                self._fwad_unsupported.add(cid)
                use_ror = True
        if use_ror:
            with _penalty_eval_ctx(mod, self.record, bf16_dual=False):
                dr, df, sqr, sqf = self._run_regime(live, xr, xf, ar, kwr, af, kwf, s_iso_sq, phase, True, False)
        slope = 0.5 * self.coeff * (sqr.mean() + sqf.mean())
        gauge = 0.5 * self.gamma_gauge * (dr.mean() + df.mean()).square()
        pen = slope + gauge
        if not collect_stats:
            return pen, {}
        return pen, {
            "applied": True, "pen": float(pen.detach()), "slope": float(slope.detach()),
            "gauge": float(gauge.detach()), "regime": "ror_math" if use_ror else "fwad", "b_reg": int(b_reg),
        }

class WFRCoreCriticPenalty:
    """Public Recipe critic penalty adapter for WFR-Core."""
    ema_critic = None
    def __init__(self, optimizer_or_recipe, optimizer=None, *, coeff=None, kappa=None, gamma_gauge=0.1,
                 chord_mix=0.9, output=None, collect_stats=False):
        self.recipe, opt = (None, optimizer_or_recipe) if optimizer is None else (optimizer_or_recipe, optimizer)
        if not hasattr(opt, "param_groups"):
            raise TypeError("critic optimizer required")
        rec = getattr(opt, "record", None)
        rec = rec if isinstance(rec, WFRCoreState) else WFRCoreState()
        self.optimizer, opt.record, opt._wfr_record = opt, rec, rec
        self.critic = getattr(opt, "critic", None)
        if isinstance(self.critic, nn.Module):
            attach_wfr_critic_hook(self.critic, rec)
        c_val = float(getattr(self.recipe, "reg_coeff", 1.0) if coeff is None else coeff)
        k_val = float(getattr(self.recipe, "reg_kappa", 1.0) if kappa is None else kappa)
        self.regularizer = WFRCorePenaltyKernel(
            record=rec, coeff=c_val, kappa=k_val, gamma_gauge=gamma_gauge, chord_mix=chord_mix,
        )
        self.initial_coeff, self.output = self.regularizer.coeff, output or first_tensor_output
        self.collect_stats, self.last_stats = bool(collect_stats), {}
    def __call__(self, critic, x_real: Tensor, x_fake: Tensor, *args, **kwargs) -> Tensor:
        mod = critic if isinstance(critic, nn.Module) else self.critic
        pen, self.last_stats = self.regularizer.penalty(
            lambda x, *a, **kw: self.output(critic(x, *a, **kw)), x_real, x_fake, *args,
            collect_stats=self.collect_stats, critic_module=mod, **kwargs)
        return pen
    def diagnostics(self) -> dict[str, float]:
        rec = self.regularizer.record
        return {"wfr_calls": float(rec.calls), "wfr_chord_phase": float(rec.chord_phase),
                "wfr_res_count": float(rec.res_count)}

__all__ = ["WFRCoreCriticPenalty", "WFRCorePenaltyKernel"]
