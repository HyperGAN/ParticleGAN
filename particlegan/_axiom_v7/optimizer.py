"""Axiom v7 L1: Law 4 width-calibrated 4B/p ME-RMS, pathology-witnessed FP32 NS & Pareto non-ascent."""

from __future__ import annotations

from copy import copy
from math import hypot, isfinite, log2, prod, sqrt

import torch
from torch import nn
from torch.optim import Optimizer

from .math_ops import (
    _pareto_bisector_weights,
    fp32_tikhonov_ns_2d,
    fp32_tikhonov_ns_batched,
    mantissa_exponent_normalize,
    me_unit_rows,
    schatten6_decay_batched,
    smoothstep01,
    solve_nonascent_multipliers,
    stable_rank_power,
    stream_dot,
    tensor_dot,
    zero_pinv_project_nonascent,
)
from .state import (
    SCHEMA_VERSION,
    clear_active_prior_rows,
    eval_probe_forward,
    get_tensor_record,
    set_active_prior_rows,
)

_F32, _F64, _BOOL, _LONG = torch.float32, torch.float64, torch.bool, torch.long
_ROLES = ("generator", "encoder", "router", "noise", "critic", "prior", "table")
_OPT_DEFAULTS = (
    ("weight_decay", 0.0),
    ("amsgrad", False),
    ("maximize", False),
    ("differentiable", False),
    ("capturable", False),
    ("foreach", None),
    ("fused", None),
)
_FP32_KEYS = ("m_unit", "v_unit", "m_prior", "ns_u")
_SCALARS = (
    ("last_step_gain", 0.0, None, True),
    ("ema_func_gain", 0.0, 1.0, True),
    ("trust_scale", 1e-4, 2.0, False),
    ("ema_step_norm", 0.0, None, False),
    ("ema_step_cos", -1.0, 1.0, False),
    ("log2_damp", -2.5, 0.0, False),
    ("crit_skew_ema", 0.0, None, False),
)
_META_KEYS = (
    "schema",
    "family",
    "direction_blend",
    "ema_step_norm_init",
    "prev_step_sketch",
    "sampled_rows",
) + tuple(s[0] for s in _SCALARS)
_SKETCH_DIM = 67
_ME_EPS_REL_SQ = 1e-12
_ME_UP_CLAMP = 0.25
_ME_WAKE_FLOOR = 0.25
_NS_RANK_TRIGGER = 1.15


def _require(ok):
    if not ok:
        raise ValueError("invalid")


def _require_keys(mapping, expected):
    _require(isinstance(mapping, dict) and set(mapping) == expected)


def _is_finite(val, low=None, high=None, strict_low=False):
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not isfinite(val):
        return False
    return (low is None or (val > low if strict_low else val >= low)) and (high is None or val <= high)


def _tensor_finite(tensor):
    return isinstance(tensor, torch.Tensor) and bool(torch.isfinite(tensor).all().item())


def _scalar_t(val, dev, dtype=_F64):
    return (
        val.to(dev, dtype).reshape(())
        if isinstance(val, torch.Tensor)
        else torch.full((), float(val), device=dev, dtype=dtype)
    )


def _is_loss(val):
    return isinstance(val, torch.Tensor) and val.ndim == 0 and bool(val.requires_grad)


def _mask_rows(src, rows):
    hit = src.new_zeros(len(src), dtype=_F32)
    hit.index_add_(0, rows, rows.new_ones(len(rows), dtype=_F32))
    return torch.where(hit.gt(0.0).unsqueeze(1), src, 0.0)


def _check_me_scalars(state_val):
    if state_val.get("log2_init", False) or "v_unit" in state_val:
        _require(_is_finite(state_val.get("log2_ref")) and _is_finite(state_val.get("log2_prev")))
        _require(_is_finite(state_val.get("v_w"), 0.0, 1.0, strict_low=True))
        return
    _require("log2_ref" not in state_val or _is_finite(state_val["log2_ref"]))
    _require("log2_prev" not in state_val or _is_finite(state_val["log2_prev"]))
    _require("v_w" not in state_val or _is_finite(state_val["v_w"], 0.0, 1.0, strict_low=True))


def _fast_g_rms(param, grad, g_norm, numel):
    if g_norm is None or g_norm >= 1e17 or param.dtype != _F32 or grad.dtype != _F32:
        return None
    g_rms = g_norm / sqrt(float(numel))
    return g_rms if 1e-15 < g_rms < 1e15 else None


def _reachable_ids(loss, param_ids):
    touched, seen, stack = set(), set(), [getattr(loss, "grad_fn", None)]
    while stack:
        if (node := stack.pop()) is None or id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(var := getattr(node, "variable", None), torch.Tensor) and id(var) in param_ids:
            touched.add(id(var))
        stack.extend(nxt for nxt, _ in getattr(node, "next_functions", ()))
    return touched


def _pack_normal_vec(normal_group, disps, dtype):
    parts = [
        (g.reshape(-1) if g.dtype == dtype else g.reshape(-1).to(dtype))
        if g is not None
        else d.new_zeros(d.numel(), dtype=dtype)
        for g, d in zip(normal_group, disps)
    ]
    return torch.cat(parts)


def _blend_dots_packed(params, origs, normals):
    disps = torch._foreach_sub(params, origs)
    dtype = _F64 if disps[0].dtype == _F64 else _F32
    d_vec = torch.cat([d.reshape(-1) if d.dtype == dtype else d.reshape(-1).to(dtype) for d in disps])
    a0_vec = _pack_normal_vec(normals[0], disps, dtype)
    d_sq, n0_sq, n0_d = tensor_dot(d_vec, d_vec), tensor_dot(a0_vec, a0_vec), tensor_dot(a0_vec, d_vec)
    if len(normals) == 1:
        v0, vd, dd = torch.stack((n0_sq, n0_d, d_sq)).tolist()
        return [vd], [v0], 0.0, dd
    a1_vec = _pack_normal_vec(normals[1], disps, dtype)
    v = torch.stack(
        (n0_sq, tensor_dot(a1_vec, a1_vec), n0_d, tensor_dot(a1_vec, d_vec), tensor_dot(a0_vec, a1_vec), d_sq)
    ).tolist()
    return [v[2], v[3]], [v[0], v[1]], v[4], v[5]


def _can_pack_blend(params):
    if len(params) <= 1:
        return False
    dev, dt = params[0].device, params[0].dtype
    total = 0
    for param in params:
        if param.device != dev or param.dtype != dt:
            return False
        total += param.numel()
    return 0 < total <= 262_144


def _blend_dots(params, origs, normals):
    if _can_pack_blend(params):
        return _blend_dots_packed(params, origs, normals)
    zero = params[0].new_zeros((), dtype=_F64)
    n0, n1 = normals[0], (normals[1] if len(normals) == 2 else None)
    n0_sq = n1_sq = n0_d = n1_d = n01 = d_sq = zero
    for idx, (param, orig) in enumerate(zip(params, origs)):
        if param.numel() == 0:
            continue
        disp = param - orig
        d_sq = d_sq + tensor_dot(disp, disp)
        a0 = n0[idx]
        if a0 is not None:
            n0_sq = n0_sq + tensor_dot(a0, a0)
            n0_d = n0_d + tensor_dot(a0, disp)
        if n1 is not None and (a1 := n1[idx]) is not None:
            n1_sq = n1_sq + tensor_dot(a1, a1)
            n1_d = n1_d + tensor_dot(a1, disp)
            if a0 is not None:
                n01 = n01 + tensor_dot(a0, a1)
    if n1 is None:
        v0, vd, dd = torch.stack((n0_sq, n0_d, d_sq)).tolist()
        return [vd], [v0], 0.0, dd
    v = torch.stack((n0_sq, n1_sq, n0_d, n1_d, n01, d_sq)).tolist()
    return [v[2], v[3]], [v[0], v[1]], v[4], v[5]


def _blend_post(ad, an2, a01, d2, alphas):
    a0, a1 = (alphas[0], alphas[1]) if len(alphas) > 1 else (alphas[0], 0.0)
    n0, n1, d0, d1 = (an2[0], an2[1], ad[0], ad[1]) if len(ad) > 1 else (an2[0], 0.0, ad[0], 0.0)
    after = max(d0 - a0 * n0 - a1 * a01, d1 - a0 * a01 - a1 * n1) if len(ad) > 1 else (d0 - a0 * n0)
    return after, max(0.0, d2 - 2.0 * (a0 * d0 + a1 * d1) + a0 * a0 * n0 + a1 * a1 * n1 + 2.0 * a0 * a1 * a01)


def _probe_rms(y_cur, y_pre):
    diff = torch.where(torch.isfinite(y_cur), y_cur.double() - y_pre.double(), 0.0)
    return torch.isfinite(y_cur).all().double(), diff.reshape(y_pre.shape[0], -1).square().mean().sqrt()


def _role_pyth(g0s, g1s):
    if (ref := next((t for t in (*g0s, *g1s) if t is not None), None)) is None:
        return None
    zero = ref.new_zeros((), dtype=_F64)
    a2, b2, dot = torch.stack(
        (stream_dot(g0s, g0s, zero), stream_dot(g1s, g1s, zero), stream_dot(g0s, g1s, zero))
    ).tolist()
    if a2 > 1e-24 and b2 > 1e-24 and isfinite(a2 + b2 + dot):
        return min(1.5, max(1.0, (sqrt(a2) + sqrt(b2)) / sqrt(max(a2 + b2 + 2.0 * dot, 1e-36))))
    return None


def _copy_pending(pending, params=None):
    if pending is None:
        return None
    return [
        [
            None if t is None else t.detach().to(p.device if params else "cpu", t.dtype).clone()
            for t, p in zip(g, params or g)
        ]
        for g in pending
    ]


def _fast_norm_lists(net_items, dev):
    fast_idx, fast_gs = [], []
    for i, (p, g, *_) in enumerate(net_items):
        if p.dtype == g.dtype == _F32 and p.device == dev and g.numel() > 0:
            fast_idx.append(i)
            fast_gs.append(g)
    return fast_idx, fast_gs


def _copy_params(dsts, srcs):
    if not dsts:
        return
    if all(p.device == dsts[0].device and p.dtype == dsts[0].dtype for p in dsts):
        torch._foreach_copy_(dsts, srcs)
    else:
        for dst, src in zip(dsts, srcs):
            dst.copy_(src)


def _sketch_row(vec_t, shift):
    flat = (
        vec_t.permute(0, 2, 3, 1).reshape(-1)
        if vec_t.ndim == 4 and vec_t.is_contiguous(memory_format=torch.channels_last)
        else vec_t.reshape(-1)
    ).detach()
    numel = flat.numel()
    if numel >= _SKETCH_DIM:
        stride = max(1, numel // _SKETCH_DIM)
        sample = flat[:: stride - (stride > 1 and stride % 2 == 0)][:_SKETCH_DIM]
        vec = sample if sample.dtype == _F32 else sample.float()
    else:
        sample = flat if flat.dtype == _F32 else flat.float()
        vec = torch.cat((sample, sample.new_zeros(_SKETCH_DIM - numel, dtype=_F32)))
    return torch.roll(vec, shifts=shift, dims=0) if shift else vec


def _me_scale_factors(log2_s, log2_prev, l2_rms, v_w, beta2):
    """Law 4.2 exponent tracking: 2-step scale-shift adaptation without beta2 collapse."""
    d_cur = l2_rms - log2_s
    d_conf = min(d_cur, log2_prev - log2_s)
    up_cap = min(30.0, max(_ME_UP_CLAMP, d_conf))
    d_eff = max(-30.0, min(up_cap, d_cur))
    new_vw = beta2 * v_w + (1.0 - beta2)
    w_new = (1.0 - beta2) / max(new_vw, 1e-30)
    w_old = 1.0 - w_new
    l2_eff = log2_s + d_eff
    hi = max(log2_s, l2_eff)
    v_scale = w_old * (2.0 ** (2.0 * (log2_s - hi))) + w_new * (2.0 ** (2.0 * (l2_eff - hi)))
    new_s = hi + 0.5 * log2(max(v_scale, 1e-300))
    return new_s, 2.0 ** (log2_s - new_s), 2.0 ** (l2_eff - new_s), new_vw, w_old, w_new


def _me_step_single(state, param, grad, rate, beta1, beta2):
    numel = param.numel()
    if numel <= 0 or rate <= 0.0:
        return
    g_u, l2_g, ok = mantissa_exponent_normalize(grad)
    if not ok.item():
        return
    l2_rms = float(l2_g.item()) - 0.5 * log2(float(numel))
    g_hat = g_u.float() * sqrt(float(numel))
    use_m = beta1 > 0.0
    if "v_unit" not in state or (use_m and "m_unit" not in state):
        state["log2_init"], state["log2_ref"], state["log2_prev"], state["v_w"] = True, l2_rms, l2_rms, 1.0 - beta2
        state["v_unit"] = g_hat.square()
        if use_m:
            state["m_unit"] = g_hat.clone()
        step = g_hat / (state["v_unit"] + _ME_EPS_REL_SQ).sqrt()
        param.add_(step.to(param.dtype), alpha=-rate)
        return
    new_s, r_old, r_new, new_vw, w_old, w_new = _me_scale_factors(
        state.get("log2_ref", l2_rms),
        state.get("log2_prev", l2_rms),
        l2_rms,
        state.get("v_w", 1.0 - beta2),
        beta2,
    )
    v_u = state["v_unit"]
    v_u.mul_(w_old * r_old * r_old).addcmul_(g_hat, g_hat, value=w_new * r_new * r_new)
    state["log2_ref"], state["log2_prev"], state["v_w"] = new_s, l2_rms, new_vw
    if use_m:
        m_u = state["m_unit"]
        m_u.mul_(beta1 * r_old).add_(g_hat, alpha=(1.0 - beta1) * r_new)
        v_eff = torch.maximum(v_u, m_u.square() * _ME_WAKE_FLOOR)
        param.add_((m_u / (v_eff + _ME_EPS_REL_SQ).sqrt()).to(param.dtype), alpha=-rate)
    else:
        num = g_hat * r_new
        param.add_((num / (v_u + _ME_EPS_REL_SQ).sqrt()).to(param.dtype), alpha=-rate)


def _apply_me_fast(init_items, rms_items, adam_items):
    """Fused foreach fast path supporting 4 B/p ME-RMS (beta1=0) and 8 B/p ME-Adam (beta1>0)."""
    if init_items:
        ps, gs, lrs = (list(col) for col in zip(*init_items))
        denoms = torch._foreach_sqrt(torch._foreach_add(torch._foreach_mul(gs, gs), _ME_EPS_REL_SQ))
        torch._foreach_addcdiv_(ps, gs, denoms, lrs)
    if rms_items:
        ps, gs, vs, v_old, v_new, g_num, lrs = (list(col) for col in zip(*rms_items))
        torch._foreach_mul_(vs, v_old)
        torch._foreach_addcmul_(vs, gs, gs, v_new)
        denoms = torch._foreach_sqrt(torch._foreach_add(vs, _ME_EPS_REL_SQ))
        nums = torch._foreach_mul(gs, g_num)
        torch._foreach_addcdiv_(ps, nums, denoms, lrs)
    if adam_items:
        ps, gs, ms, vs, m_old, g_new, v_old, v_new, lrs = (list(col) for col in zip(*adam_items))
        torch._foreach_mul_(ms, m_old)
        torch._foreach_add_(ms, torch._foreach_mul(gs, g_new))
        torch._foreach_mul_(vs, v_old)
        torch._foreach_addcmul_(vs, gs, gs, v_new)
        v_eff = torch._foreach_maximum(vs, torch._foreach_mul(torch._foreach_mul(ms, ms), _ME_WAKE_FLOOR))
        denoms = torch._foreach_sqrt(torch._foreach_add(v_eff, _ME_EPS_REL_SQ))
        torch._foreach_addcdiv_(ps, ms, denoms, lrs)


def _module_weight_fan_in(mod):
    if isinstance(mod, nn.Linear):
        return int(mod.in_features)
    if isinstance(mod, nn.Conv2d):
        w = mod.weight
        return int(w.shape[1] * w.shape[2] * w.shape[3])
    if isinstance(mod, nn.ConvTranspose2d):
        w = mod.weight
        return max(1, int((w.shape[0] // max(1, int(mod.groups))) * w.shape[2] * w.shape[3]))
    return None


def collect_conv_layouts(modules):
    """Map Conv2d/ConvTranspose2d weight ids to ``(is_transposed, groups)``."""
    return {
        id(mod.weight): (isinstance(mod, nn.ConvTranspose2d), int(mod.groups))
        for root in modules
        if isinstance(root, nn.Module)
        for mod in root.modules()
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d))
    }


def collect_fan_in_map(modules):
    """Map module parameter ids to effective operator fan-in (exact 2D Linear == 4D Conv1x1 parity)."""
    out = {}
    for root in modules:
        if not isinstance(root, nn.Module):
            continue
        for mod in root.modules():
            fan = _module_weight_fan_in(mod)
            if fan is not None:
                if hasattr(mod, "weight") and isinstance(mod.weight, torch.Tensor):
                    out[id(mod.weight)] = fan
                if hasattr(mod, "bias") and isinstance(mod.bias, torch.Tensor):
                    out[id(mod.bias)] = max(fan, 64)
    return out


def _is_ns_eligible(param, conv_layouts):
    """Law 4.2 eligibility: 2D Linear and ungrouped 1x1 Conv2d (exact parity, 0 cost on k>1 Conv)."""
    if param.ndim == 2:
        return min(param.shape[0], param.shape[1]) >= 2
    if param.ndim == 4 and param.shape[2] == 1 and param.shape[3] == 1:
        is_t, groups = conv_layouts.get(id(param), (False, 1))
        return (not is_t) and groups == 1 and min(param.shape[0], param.shape[1]) >= 2
    return False


def _view_2d(tensor):
    return tensor.view(tensor.shape[0], tensor.shape[1]) if tensor.ndim == 4 else tensor


class AxiomV7Optimizer(Optimizer):
    """Law 4 width-calibrated 4 B/p ME-RMS, pathology-witnessed FP32 NS & Pareto non-ascent."""

    family = recipe_optimizer_family = "axiom_v7"
    _SUPPORTS_ZEROSYNC_V4_TENSORS: bool = True
    ema_critic = anchor = guard = latent_damping = latent_history = direct_response = direct_history = None

    def __init__(
        self,
        params,
        *,
        lr=0.016,
        betas=(0.0, 0.999),
        eps=1e-8,
        smoothing=0.05,
        direction_blend=False,
        critic=None,
        record=None,
        conv_layouts=None,
        **options,
    ):
        self._check_init(lr, betas, eps, smoothing, direction_blend, options)
        self.smoothing, self.direction_blend, self.critic = float(smoothing), direction_blend, critic
        self.record = self._axiom_v7_record = record
        self._prev_sketch = self._protected = None
        self._conv_layouts = dict(conv_layouts) if conv_layouts else {}
        self._fan_in_map: dict[int, int] = {}
        self._sampled_rows, self._row_scales, self._probe_ids = {}, {}, set()
        self._g_scale = self._wakeup_boost = self._prior_scale = 1.0
        self.last_step_gain = self.ema_func_gain = self.trust_scale = 1.0
        self.ema_step_norm = self.ema_step_cos = self.log2_damp = self.crit_skew_ema = 0.0
        self.ema_step_norm_init = False
        self.constraint_geometry_stats = dict(
            steps=0, projected_steps=0, max_derivative_before=0.0, max_derivative_after=0.0
        )
        self.direction_blend_stats = dict(
            conflict_steps=0, blended_steps=0, pareto_stalls=0, retained_norm_ratio_sum=0.0, max_retained_norm_ratio=0.0
        )
        self._reset_counts()
        role0 = "critic" if critic is not None else "generator"
        defaults = {
            **dict(_OPT_DEFAULTS),
            "lr": float(lr),
            "betas": tuple(float(b) for b in betas),
            "eps": float(eps),
            "role": role0,
            **options,
        }
        super().__init__(params, defaults)
        for group in self.param_groups:
            group["role"] = role = group.get("role", group.get("forge_role", role0))
            _require(role in _ROLES)
            is_prior = role in ("prior", "table")
            if is_prior:
                _require(len(group["params"]) == 1 and group["params"][0].ndim == 2)
                group.setdefault("sampled_rows_required", role == "prior")
            group["algorithm"] = "axiom_prior" if is_prior else "axiom_v7"
        if isinstance(critic, nn.Module):
            self.bind_module_layouts((critic,))

    def _reset_counts(self):
        self.ns_2d_activations = self.fast_path_steps = self.trust_backtracks_total = self.probe_consumptions = 0
        self.last_probe_consumed = False

    @staticmethod
    def _check_init(lr, betas, eps, smoothing, direction_blend, options):
        _require(
            _is_finite(lr, 0.0)
            and _is_finite(eps, 0.0, strict_low=True)
            and _is_finite(smoothing, 0.0)
            and type(direction_blend) is bool
            and len(betas) == 2
        )
        for beta in betas:
            _require(_is_finite(beta, 0.0) and beta < 1.0)
        allowed = {k for k, _ in _OPT_DEFAULTS}
        for key, val in options.items():
            if key not in allowed:
                raise TypeError(key)
            _require(val in (None, False, 0, 0.0))

    def bind_module_layouts(self, modules):
        self._conv_layouts.update(collect_conv_layouts(modules))
        self._fan_in_map.update(collect_fan_in_map(modules))

    def _param_op_scale(self, param):
        """Law 4.1 width/operator fan-in calibration (1/sqrt(max(n_in_eff, 16)); 1D capped)."""
        pid = id(param)
        if pid in self._fan_in_map:
            n_in = self._fan_in_map[pid]
            floor = 64 if param.ndim <= 1 else 16
            return 1.0 / sqrt(float(max(n_in, floor)))
        if param.ndim <= 1:
            return 1.0 / sqrt(float(max(param.numel() * 4, 64)))
        if param.ndim == 4 and pid in self._conv_layouts:
            is_t, groups = self._conv_layouts[pid]
            c_in = (param.shape[0] // max(1, groups)) if is_t else param.shape[1]
            n_in = c_in * param.shape[2] * param.shape[3]
            return 1.0 / sqrt(float(max(n_in, 16)))
        n_in = prod(param.shape[1:]) if param.ndim >= 2 else 64
        return 1.0 / sqrt(float(max(n_in, 16)))

    def _active_record(self):
        if (rec := self.record if self.record is not None else self._axiom_v7_record) is not None:
            return rec
        return next((found for p in self._parameters() if (found := get_tensor_record(p)) is not None), None)

    def _parameters(self):
        return [param for group in self.param_groups for param in group["params"]]

    def set_generator_probe_parameters(self, parameters):
        self._probe_ids = {id(param) for param in parameters}

    def bind_origin_sample(self, sample):
        pass

    def set_sampled_rows(self, param, rows):
        row_t = torch.as_tensor(rows).reshape(-1).to(param.device, _LONG)
        if row_t.device.type == "cpu" and row_t.numel():
            _require(not ((row_t < 0).any().item() or (row_t >= len(param)).any().item()))
        prev = self._sampled_rows.get(param)
        self._sampled_rows[param] = row_t if prev is None else torch.cat((prev, row_t))
        set_active_prior_rows(param, self._sampled_rows[param])
        if (rec := self._active_record()) is not None:
            rec._active_prior_table, rec._active_batch_rows = param, row_t.detach()

    def sampled_rows_for(self, param):
        return (
            None
            if param not in self._sampled_rows
            else torch.unique(self._sampled_rows[param], sorted=True).detach().clone()
        )

    def clear_sampled_rows(self):
        for param in self._sampled_rows:
            clear_active_prior_rows(param)
        self._sampled_rows.clear()
        self._row_scales.clear()
        if (rec := self._active_record()) is not None:
            rec._active_prior_table = rec._active_batch_rows = None

    def set_row_scales(self, param, scales):
        if scales is None:
            self._row_scales.pop(param, None)
        else:
            self._row_scales[param] = scales.detach().to(param.device, _F32)

    def bind_axiom_modulation(self, *, g_scale=1.0, wakeup_boost=1.0, prior_scale=1.0):
        self._g_scale = g_scale.detach() if isinstance(g_scale, torch.Tensor) else float(g_scale)
        self._wakeup_boost = wakeup_boost.detach() if isinstance(wakeup_boost, torch.Tensor) else float(wakeup_boost)
        self._prior_scale = float(prior_scale)

    bind_v4_modulation = bind_axiom_modulation

    def _collect_normal(self, overrides=None, *, clone=False, only_ids=None):
        out = []
        for group in self.param_groups:
            sampled = group["algorithm"] == "axiom_prior" and group.get("sampled_rows_required", True)
            for param in group["params"]:
                if only_ids is not None and id(param) not in only_ids:
                    out.append(None)
                    continue
                has_ov = overrides is not None and id(param) in overrides
                src = overrides[id(param)] if has_ov else (None if param.grad is None else param.grad.detach())
                if src is not None and sampled:
                    _require(param in self._sampled_rows)
                    src = _mask_rows(src, self._sampled_rows[param])
                elif src is not None and clone and not has_ov:
                    src = src.clone()
                out.append(src)
        return out

    def bind_protected_from_grads(self):
        if not self.direction_blend:
            return
        _require(self._protected is None)
        b1_ids = {id(p) for g in self.param_groups if g["betas"][0] > 0.0 for p in g["params"]}
        self._protected = [self._collect_normal(only_ids=b1_ids)] if b1_ids else [[None] * len(self._parameters())]

    def bind_protected_losses(self, losses, *, protected_evaluator=None):
        """Capture one or two protected loss gradients via standard ``.backward``."""
        del protected_evaluator
        if not self.direction_blend:
            return
        loss_t = tuple(losses)
        _require(self._protected is None and 1 <= len(loss_t) <= 2 and all(_is_loss(x) for x in loss_t))
        params = self._parameters()
        trainable = [p for p in params if p.requires_grad]
        saved = [None if p.grad is None else p.grad.detach().clone() for p in params]
        normals = []
        try:
            for loss_k in loss_t:
                for param in params:
                    param.grad = None
                if trainable:
                    loss_k.backward(retain_graph=True, inputs=trainable)
                normals.append(self._collect_normal())
        finally:
            for param, grad in zip(params, saved):
                param.grad = grad
        self._protected = normals

    def backward_with_protected(self, loss_gan, aux_loss=None):
        """Backpropagate ``loss_gan`` + optional ``aux_loss``, protecting only aux-touched params."""
        _require(_is_loss(loss_gan) and not (self.direction_blend and self._protected is not None))
        has_aux = _is_loss(aux_loss)
        loss_gan.backward()
        if not self.direction_blend:
            if has_aux:
                aux_loss.backward()
            return
        params = self._parameters()
        if not has_aux:
            self._protected = [[None] * len(params)]
            return
        touched = _reachable_ids(aux_loss, {id(p) for p in params})
        if not touched:
            aux_loss.backward()
            self._protected = [[None] * len(params)]
            return
        saved = {id(p): (None if p.grad is None else p.grad.detach().clone()) for p in params if id(p) in touched}
        aux_loss.backward()
        self._protected = [self._collect_normal(saved, only_ids=touched)]

    def abort_pending(self):
        self.clear_sampled_rows()
        self._g_scale = self._wakeup_boost = self._prior_scale = 1.0
        self._protected = None

    def _snr_sketch(self, pairs, dev):
        """Prime-67 sketch on SNR-normalized update directions (eliminates BN-DCGAN chatter trap)."""
        rows, weights = [], []
        for idx, (param, grad) in enumerate(pairs):
            if (numel := grad.numel()) <= 0:
                continue
            v_u = self.state[param].get("v_unit")
            src = grad.float() / (v_u + _ME_EPS_REL_SQ).sqrt() if isinstance(v_u, torch.Tensor) else grad
            rows.append(_sketch_row(src, (idx * 17) % _SKETCH_DIM))
            weights.append(sqrt(float(numel)))
        if not rows:
            return torch.zeros(_SKETCH_DIM, dtype=_F32, device=dev), torch.zeros((), dtype=_BOOL, device=dev)
        stacked = torch.stack(rows) if all(r.device == dev for r in rows) else torch.stack([r.to(dev) for r in rows])
        w_t = stacked.new_tensor(weights).unsqueeze(1)
        acc = (me_unit_rows(stacked, need_log2=False)[0] * w_t).sum(dim=0)
        norm = acc.norm()
        ok = torch.isfinite(norm) & (norm > 0.0)
        return torch.where(ok, acc / norm.clamp_min(1e-30), 0.0), ok

    def _two_obj_pyth(self):
        if self._protected is None or len(self._protected) != 2:
            return {}
        n0, n1 = self._protected
        by_role, idx = {}, 0
        for group in self.param_groups:
            pids, g0s, g1s = by_role.setdefault(group["role"], ([], [], []))
            for param in group["params"]:
                pids.append(id(param))
                if param.grad is not None and param.numel() > 0:
                    g0s.append(n0[idx])
                    g1s.append(n1[idx])
                idx += 1
        boosts = {}
        for pids, g0s, g1s in by_role.values():
            if (boost := _role_pyth(g0s, g1s)) is not None:
                for pid in pids:
                    boosts[pid] = boost
        return boosts

    def _prep_prior(self, param, grad, group, beta1):
        """Median-guarded prior-row normalization (reverts outlier-dominated rms_l2 regression)."""
        state, row_sc, req = self.state[param], self._row_scales.get(param), group.get("sampled_rows_required", True)
        if req:
            row_idx = torch.sort(self._sampled_rows[param])[0] if row_sc is None else self.sampled_rows_for(param)
        else:
            row_idx = torch.arange(len(param), device=param.device, dtype=_LONG)
        if row_idx is None or row_idx.numel() == 0:
            return None
        dedup = row_idx.new_ones(len(row_idx), dtype=_BOOL)
        if req and row_sc is None:
            dedup[1:] = row_idx[1:] != row_idx[:-1]
        dedup = dedup.unsqueeze(1)
        direct = grad[row_idx].float()
        if beta1 > 0.0:
            fin = torch.isfinite(direct).all(dim=-1, keepdim=True)
            m_prior = state.setdefault("m_prior", param.new_zeros(param.shape, dtype=_F32))
            m_prev = m_prior[row_idx]
            direct = torch.where(fin, m_prev.mul(beta1).add(torch.where(fin, direct, 0.0), alpha=1.0 - beta1), m_prev)
            m_prior.index_add_(0, row_idx, (direct - m_prev) * dedup.float())
        unit, l2_rows, ok_rows = me_unit_rows(direct)
        valid = dedup & ok_rows
        n_valid = valid.float().sum()
        # Median active row log2-norm (0 host syncs via masked sort).
        flat_v = valid.squeeze(1)
        flat_l2 = torch.where(flat_v, l2_rows.squeeze(1), float("inf"))
        sorted_l2 = flat_l2.sort().values
        mid_idx = (n_valid.long() // 2).clamp(0, max(0, len(sorted_l2) - 1))
        med_l2 = torch.where(n_valid > 0.0, sorted_l2[mid_idx], 0.0)
        return param, row_idx, row_sc, unit, l2_rows, valid, n_valid.double(), med_l2.double()

    @staticmethod
    def _update_prior_ref(state, med_l2, has_valid, beta2):
        if not has_valid:
            return state.get("log2_ref", 0.0)
        if not state.get("log2_init", False):
            state["log2_init"], state["log2_ref"], state["log2_prev"], state["v_w"] = (
                True,
                med_l2,
                med_l2,
                1.0 - beta2,
            )
            return med_l2
        new_s, _, _, new_vw, _, _ = _me_scale_factors(
            state.get("log2_ref", med_l2),
            state.get("log2_prev", med_l2),
            med_l2,
            state.get("v_w", 1.0 - beta2),
            beta2,
        )
        state["log2_ref"], state["log2_prev"], state["v_w"] = new_s, med_l2, new_vw
        return new_s

    def _finish_priors(self, pre_priors, synced, offset, s_osc):
        cursor = offset
        for lr_p, beta2, item in pre_priors:
            if item is None:
                continue
            n_valid, med_l2, cursor = synced[cursor], synced[cursor + 1], cursor + 2
            if lr_p <= 0.0:
                continue
            param, row_idx, row_sc, unit, l2_rows, valid, _, _ = item
            ref_l2 = self._update_prior_ref(self.state[param], med_l2, n_valid > 0.0, beta2)
            ratio = torch.exp2((ref_l2 - l2_rows).clamp(-20.0, 20.0))
            gain = torch.rsqrt(ratio.clamp_min(1.0).square() + (s_osc * ratio).square())
            upd = torch.where(valid, unit * gain, 0.0)
            if row_sc is not None and len(row_sc) == len(row_idx):
                upd = upd * row_sc.unsqueeze(1)
            param.index_add_(0, row_idx, upd.to(param.dtype), alpha=-lr_p)

    def _collect_ns_ranks(self, net_items):
        """Cheap O(mn) 1-step cached power-iteration stable-rank witnesses (Law 4.2)."""
        ns_indices, rank_tensors = [], []
        for idx, (param, *_) in enumerate(net_items):
            if not _is_ns_eligible(param, self._conv_layouts):
                continue
            mat_2d = _view_2d(param.detach())
            st = self.state[param]
            rank_t, vec_u = stable_rank_power(mat_2d, iters=1, init_v=st.get("ns_u"), return_v=True)
            st["ns_u"] = vec_u
            ns_indices.append(idx)
            rank_tensors.append(rank_t.double())
        return ns_indices, rank_tensors

    def _apply_ns_buckets(self, ns_buckets):
        """Apply strictly FP32 Tikhonov NS + Schatten-6 decay to pathology-witnessed 2D/1x1 layers."""
        for (_, _), bucket in ns_buckets.items():
            params, grads, rates = (list(col) for col in zip(*bucket))
            g_stack = torch.stack([_view_2d(g.detach()).float() for g in grads])
            w_stack = torch.stack([_view_2d(p.detach()).float() for p in params])
            ns_dirs = fp32_tikhonov_ns_batched(g_stack, steps=5, rel_smooth=self.smoothing)
            decay = schatten6_decay_batched(w_stack, rates, lam=0.25, tau=2.0)
            self.ns_2d_activations += len(params)
            for param, ns_d, dec, rate in zip(params, ns_dirs, decay, rates):
                upd = (-rate * ns_d + dec).view_as(param)
                param.add_(upd.to(param.dtype))

    @staticmethod
    def _queue_me_item(state, p, g, g_rms, rate, beta1, beta2, init_items, rms_items, adam_items):
        l2_rms, use_m = log2(g_rms), beta1 > 0.0
        if "v_unit" not in state or (use_m and "m_unit" not in state):
            g_hat = g / g_rms
            state["log2_init"], state["log2_ref"], state["log2_prev"], state["v_w"] = True, l2_rms, l2_rms, 1.0 - beta2
            state["v_unit"] = g_hat.square()
            if use_m:
                state["m_unit"] = g_hat.clone()
            init_items.append((p, g_hat, -rate))
            return
        new_s, r_old, r_new, new_vw, w_old, w_new = _me_scale_factors(
            state.get("log2_ref", l2_rms),
            state.get("log2_prev", l2_rms),
            l2_rms,
            state.get("v_w", 1.0 - beta2),
            beta2,
        )
        state["log2_ref"], state["log2_prev"], state["v_w"] = new_s, l2_rms, new_vw
        if use_m:
            adam_items.append(
                (
                    p,
                    g,
                    state["m_unit"],
                    state["v_unit"],
                    beta1 * r_old,
                    (1.0 - beta1) * r_new / g_rms,
                    w_old * r_old * r_old,
                    w_new * r_new * r_new / (g_rms * g_rms),
                    -rate,
                )
            )
            return
        rms_items.append(
            (
                p,
                g,
                state["v_unit"],
                w_old * r_old * r_old,
                w_new * r_new * r_new / (g_rms * g_rms),
                r_new / g_rms,
                -rate,
            )
        )

    def _step_network(self, net_items, norm_map, rank_map, coh, g_mult, d_mult):
        init_items, rms_items, adam_items, ns_buckets = [], [], [], {}
        global_blowup = (self.ema_func_gain < 0.55) or (self.last_step_gain < 0.85)
        for i, (p, g, lr_p, beta1, beta2, is_gen) in enumerate(net_items):
            op_sc = self._param_op_scale(p)
            rate = lr_p * op_sc * (g_mult if is_gen else d_mult) * coh
            if rate <= 0.0 or (numel := p.numel()) <= 0:
                continue
            r_stable = rank_map.get(i)
            if r_stable is not None and (r_stable < _NS_RANK_TRIGGER or global_blowup):
                w2 = _view_2d(p)
                ns_rate = lr_p * (g_mult if is_gen else d_mult) * coh / sqrt(float(max(w2.shape[0], w2.shape[1])))
                ns_buckets.setdefault((w2.shape[0], w2.shape[1]), []).append((p, g, ns_rate))
                continue
            state = self.state[p]
            if (g_rms := _fast_g_rms(p, g, norm_map.get(i), numel)) is None:
                _me_step_single(state, p, g, rate, beta1, beta2)
                continue
            self._queue_me_item(state, p, g, g_rms, rate, beta1, beta2, init_items, rms_items, adam_items)
        if ns_buckets:
            self._apply_ns_buckets(ns_buckets)
        if init_items or rms_items or adam_items:
            self.fast_path_steps += 1
            _apply_me_fast(init_items, rms_items, adam_items)

    @staticmethod
    def _flush_trust(rec, y_probe, y_pre, pre_gain):
        dev = y_probe.device
        keys, tensors = rec.take_pending_ema_tensors() if hasattr(rec, "take_pending_ema_tensors") else ([], [])
        packed = torch.stack(
            [*_probe_rms(y_probe, y_pre), _scalar_t(pre_gain, dev), *(t.to(dev, _F64) for t in tensors)]
        ).tolist()
        if tensors:
            rec.apply_flushed_ema_values(keys, packed[3:])
        return packed[0], packed[1], packed[2]

    def _backtrack_trust(self, cache, rec, deltas, coord_sc, d_obs, d_min, d_max):
        """Law 4.1/4.2 contractive verified trust envelope (capped <= 2.0; removes 16x blowup)."""
        gen_mod, args, kwargs, y_pre = cache

        def _eval(alpha):
            for param, orig, delta in deltas:
                param.copy_(orig + delta * alpha)
            y_cur = eval_probe_forward(gen_mod, args, kwargs, rec)
            if y_cur is None or y_cur.shape != y_pre.shape:
                return float("inf")
            fin, rms = torch.stack(_probe_rms(y_cur, y_pre)).tolist()
            return rms / coord_sc if fin > 0.5 else float("inf")

        alpha = 1.0
        if d_min > 0.0 and self.trust_scale < 1.0 and isfinite(d_obs) and 1e-12 < d_obs < d_min:
            alpha = min(2.0, max(1.0, d_min / (d_obs + d_min / 2.0)))
            d_obs = _eval(alpha)
        for _ in range(4):
            if d_obs <= d_max:
                break
            self.trust_backtracks_total += 1
            nxt = min(0.5 * alpha, 0.9 * alpha * d_max / d_obs) if isfinite(d_obs) and d_obs > 1e-30 else 0.1 * alpha
            alpha = max(1e-4, nxt)
            d_obs = _eval(alpha)
        if not isfinite(d_obs) or d_obs > d_max:
            alpha = max(1e-4, 0.5 * alpha)
            for param, orig, delta in deltas:
                param.copy_(orig + delta * alpha)
        return alpha, d_obs

    def _update_func_gain(self, alpha, d_obs, d_max, pg_val, s_therm):
        if alpha < 1.0:
            self.ema_func_gain = 0.70 * self.ema_func_gain + 0.30 * max(0.05, min(1.0, pg_val * alpha))
            self.trust_scale = max(1e-4, min(2.0, 0.70 * self.trust_scale + 0.30 * alpha))
        elif s_therm >= 0.5 and isfinite(d_obs):
            if d_max / max(d_obs, 1e-12) * pg_val > 1.5 and self.ema_func_gain < 1.0:
                self.ema_func_gain = 0.995 * self.ema_func_gain + 0.005
            self.trust_scale = max(1e-4, min(2.0, 0.90 * self.trust_scale + 0.10 * min(2.0, alpha)))

    def _finish_trust(self, rec, is_critic, gen_probe, tracked, info, stiff_gate):
        if not (gen_probe and tracked):
            if rec is not None and not is_critic:
                rec._g_probe_cache = None
            return 1.0, False
        cache, rec._g_probe_cache = rec._g_probe_cache, None
        gen_mod, args, kwargs, y_pre = cache
        deltas = [(p, o, (p - o).detach()) for p, o in tracked]
        y_probe = eval_probe_forward(gen_mod, args, kwargs, rec)
        if y_probe is None or y_probe.shape != y_pre.shape:
            return 1.0, False
        pre_gain, step_sc, s_therm, is_simp = info
        fin0, rms0, pg_val = self._flush_trust(rec, y_probe, y_pre, pre_gain)
        coord_sc = max(1e-30, float(getattr(rec, "ema_data_scale", 1.0)) / sqrt(max(1, y_pre[0].numel())))
        push_res = float(getattr(rec, "ema_push_res", 0.0))
        d_max = (0.045 + 0.16 * min(1.5, push_res)) * step_sc
        d_min = 0.012 * smoothstep01((push_res - 0.18) / 0.25) * step_sc if (not is_simp and s_therm > 0.10) else 0.0
        alpha, d_obs = self._backtrack_trust(
            cache, rec, deltas, coord_sc, (rms0 / coord_sc) if fin0 > 0.5 else float("inf"), d_min, d_max
        )
        self._update_func_gain(alpha, d_obs, d_max, pg_val, s_therm)
        rec.g_func_gain = float((1.0 - stiff_gate) * self.ema_func_gain + stiff_gate)
        return alpha, True

    @staticmethod
    def _apply_projected(params, origs, normals, alphas, *, replace_zero=False):
        active = [(alpha, grp) for alpha, grp in zip(alphas, normals) if alpha != 0.0]
        for idx, (param, orig) in enumerate(zip(params, origs)):
            dtype = _F64 if param.dtype == _F64 else _F32
            delta = torch.zeros_like(param, dtype=dtype) if replace_zero else (param - orig).to(dtype)
            for alpha, grp in active:
                if (normal := grp[idx]) is not None:
                    delta.add_(normal if normal.dtype == dtype else normal.to(dtype), alpha=-alpha)
            param.copy_(orig + delta.to(param.dtype))

    def _solve_conflict(self, n_cons, ad, an2, a01, d2):
        blend = self.direction_blend_stats
        blend["conflict_steps"] += 1
        if n_cons == 2 and an2[0] > 0.0 and an2[1] > 0.0:
            rho = a01 / sqrt(an2[0] * an2[1])
            if rho <= -1.0 + 2e-24:
                blend["pareto_stalls"] += 1
                return (0.0, 0.0), True, True, None
        blend["blended_steps"] += 1
        alphas, is_zero, proj = solve_nonascent_multipliers(ad, an2, d2, a01)
        bis = None
        if is_zero and n_cons == 2 and an2[0] > 0.0 and an2[1] > 0.0:
            len0, len1 = sqrt(an2[0]), sqrt(an2[1])
            rho = max(-1.0, min(1.0, a01 / (len0 * len1)))
            if rho < -0.95:
                bis = _pareto_bisector_weights(len0, len1, rho, d2)
        return alphas, is_zero, proj, bis

    def _apply_dir_blend(self, active_idx, active_params, active_origs):
        if self._protected is None:
            return
        stats, blend = self.constraint_geometry_stats, self.direction_blend_stats
        if not active_idx:
            stats["steps"] += 1
            return
        normals = [[grp[i] for i in active_idx] for grp in self._protected]
        ad, an2, a01, d2 = _blend_dots(active_params, active_origs, normals)
        if not all(map(isfinite, (*ad, *an2, a01, d2))):
            _copy_params(active_params, active_origs)
            raise ValueError("invalid")
        bmax = max(ad)
        proj, after = False, bmax
        if bmax > 0.0:
            alphas, is_zero, proj, bis = self._solve_conflict(len(normals), ad, an2, a01, d2)
            if is_zero and bis is not None:
                self._apply_projected(active_params, active_origs, normals, bis, replace_zero=True)
                b0, b1 = bis
                d0_new = -(b0 * an2[0] + b1 * a01)
                d1_new = -(b0 * a01 + b1 * an2[1])
                after = max(d0_new, d1_new)
                after_sq = max(0.0, b0 * b0 * an2[0] + b1 * b1 * an2[1] + 2.0 * b0 * b1 * a01)
            elif is_zero:
                _copy_params(active_params, active_origs)
                after = after_sq = 0.0
            else:
                self._apply_projected(active_params, active_origs, normals, alphas)
                after, after_sq = _blend_post(ad, an2, a01, d2, alphas)
            ratio = sqrt(after_sq / d2) if d2 > 0.0 else 0.0
            blend["retained_norm_ratio_sum"] += ratio
            blend["max_retained_norm_ratio"] = max(blend["max_retained_norm_ratio"], ratio)
        stats["steps"] += 1
        stats["projected_steps"] += int(proj)
        stats["max_derivative_before"] = max(stats["max_derivative_before"], bmax)
        stats["max_derivative_after"] = max(stats["max_derivative_after"], after)

    def _validate_grad(self, param, grad, is_prior, req):
        _require(not grad.is_sparse and not grad.is_complex())
        if is_prior and req:
            _require(param in self._sampled_rows)

    def _track_probe(self, gen_probe, param):
        return gen_probe and (not self._probe_ids or id(param) in self._probe_ids)

    def _partition_params(self, lr_scale, gen_probe, pyth):
        pairs, net_items, prior_items, tracked, dev = [], [], [], [], None
        prior_boost = self._prior_scale < 1.0
        for group in self.param_groups:
            is_prior, req = group["algorithm"] == "axiom_prior", group.get("sampled_rows_required", True)
            is_gen, (beta1, beta2) = group["role"] != "critic", group["betas"]
            base_lr = group["lr"] * lr_scale * (self._prior_scale if is_prior else 1.0)
            for param in group["params"]:
                if (grad := param.grad) is None:
                    continue
                self._validate_grad(param, grad, is_prior, req)
                dev = param.device if dev is None else dev
                self.state[param]["step"] = self.state[param].get("step", 0) + 1
                lr_p = base_lr * pyth.get(id(param), 1.0)
                if is_prior:
                    prior_items.append((param, grad, lr_p, max(beta1, 0.75) if prior_boost else beta1, beta2, group))
                    continue
                pairs.append((param, grad))
                if lr_p <= 0.0:
                    continue
                if self._track_probe(gen_probe, param):
                    tracked.append((param, param.detach().clone()))
                net_items.append((param, grad, lr_p, beta1, beta2, is_gen))
        return pairs, net_items, prior_items, tracked, dev

    @staticmethod
    def _critic_coupling(is_critic, rec, dev):
        """Law 4.3 closed-loop D/G balance bounded in [0.5, 1.5]."""
        if not is_critic or rec is None:
            return 1.0
        has_dev = hasattr(rec, "dev_ema")
        if not has_dev and not getattr(rec, "margin_initialized", False):
            return 1.0
        g_gain = float(getattr(rec, "g_func_gain", 1.0))
        ema_m = rec.dev_ema("ema_margin", dev) if has_dev else float(getattr(rec, "ema_margin", 0.0))
        if g_gain < 0.75:
            gate = smoothstep01((ema_m - 0.28) / 0.22) * smoothstep01((1.40 - ema_m) / 0.30)
            if has_dev:
                gate = torch.where(rec.dev_ema("margin_initialized", dev) > 0.5, gate, 0.0)
            return 1.0 + gate * (max(0.50, g_gain) - 1.0)
        # Mild anti-saturation brake if critic margin runs far ahead (> 4.0)
        sat = smoothstep01((ema_m - 4.0) / 3.0)
        if has_dev:
            sat = torch.where(rec.dev_ema("margin_initialized", dev) > 0.5, sat, 0.0)
        return 1.0 - 0.35 * sat

    def _record_controls(self, rec, is_critic):
        if rec is None:
            return 1.0, 1.0, False, False, False
        step_sc, s_therm = float(getattr(rec, "step_scale", 1.0)), float(getattr(rec, "thermal_scale", 1.0))
        is_simp, is_cond = bool(getattr(rec, "_simplicial_step", False)), bool(getattr(rec, "cond_initialized", False))
        gen_probe = not is_critic and not is_simp and not is_cond and len(self._protected or ()) < 2
        gen_probe = (
            gen_probe
            and getattr(rec, "_g_probe_cache", None) is not None
            and bool(getattr(rec, "_enable_secant_probe", True))
        )
        return step_sc, s_therm, is_simp, is_cond, gen_probe

    def _resolve_modulations(self, is_critic, rec, dev):
        fg_val = 1.0 if self.ema_func_gain >= 0.75 else self.ema_func_gain
        wb, gs = self._wakeup_boost, self._g_scale
        pre_gain = (
            (wb.to(dev, _F64).reshape(()) * fg_val).clamp_max(1.0)
            if isinstance(wb, torch.Tensor)
            else min(1.0, wb * fg_val)
        )
        if isinstance(gs, torch.Tensor) or isinstance(pre_gain, torch.Tensor):
            g_mult = _scalar_t(gs, dev) * _scalar_t(pre_gain, dev)
        else:
            g_mult = gs * pre_gain
        return pre_gain, g_mult, self._critic_coupling(is_critic, rec, dev)

    def _sync_step_pack(self, pairs, prior_items, net_items, g_mult, d_mult, dev):
        has_hist = self._prev_sketch is not None
        sketch, ok_sk = self._snr_sketch(pairs, dev)
        cos_t = (
            (sketch * self._prev_sketch.to(dev, _F32)).sum().double().clamp(-1.0, 1.0)
            if has_hist
            else ok_sk.new_zeros((), dtype=_F64)
        )
        pre_priors = [(lr_p, b2_p, self._prep_prior(p, g, grp, b1_p)) for p, g, lr_p, b1_p, b2_p, grp in prior_items]
        ns_indices, rank_tensors = self._collect_ns_ranks(net_items)
        head = [ok_sk.double(), cos_t]
        g_idx = d_idx = -1
        if isinstance(g_mult, torch.Tensor):
            g_idx = len(head)
            head.append(g_mult)
        if isinstance(d_mult, torch.Tensor):
            d_idx = len(head)
            head.append(d_mult.to(dev, _F64).reshape(()))
        prior_off = len(head)
        for _, _, item in pre_priors:
            if item is not None:
                head.extend((item[6], item[7]))
        rank_off = len(head)
        head.extend(rank_tensors)
        fast_idx, fast_gs = _fast_norm_lists(net_items, dev)
        norm_off = len(head)
        head_t = torch.stack(head)
        synced = (
            torch.cat((head_t, torch.stack(torch._foreach_norm(fast_gs)).double())) if fast_gs else head_t
        ).tolist()
        if pairs and (not has_hist or synced[0] > 0.5):
            self._prev_sketch = sketch
        rank_map = dict(zip(ns_indices, synced[rank_off : rank_off + len(ns_indices)]))
        norm_map = dict(zip(fast_idx, synced[norm_off : norm_off + len(fast_idx)]))
        return (
            has_hist,
            synced,
            prior_off,
            pre_priors,
            norm_map,
            rank_map,
            synced[g_idx] if g_idx >= 0 else float(g_mult),
            synced[d_idx] if d_idx >= 0 else float(d_mult),
        )

    def _observe_step_rms(self, rec, is_critic, norm_map, net_items, gm_val, coh):
        step_rms = sqrt(sum(v * v for v in norm_map.values()) / max(1, len(norm_map))) if norm_map else 0.0
        spike = (not self.ema_step_norm_init) or (step_rms > 1.5 * max(self.ema_step_norm, 1e-12))
        if step_rms > 0.0:
            self.ema_step_norm = 0.90 * self.ema_step_norm + 0.10 * step_rms if self.ema_step_norm_init else step_rms
            self.ema_step_norm_init = True
            if rec is not None:
                rec.observe_player_rms("critic" if is_critic else "generator", step_rms)
                if not is_critic and net_items:
                    rec.eta_eff_g = max(1e-5, float(net_items[0][2] * gm_val * coh))
        return spike

    def _update_coherence(self, has_hist, synced, ema_fg):
        ema_cos = (0.90 * self.ema_step_cos + 0.10 * synced[1]) if (has_hist and synced[0] > 0.5) else self.ema_step_cos
        g_down, g_up = smoothstep01((-0.50 - ema_cos) / 0.20), smoothstep01((ema_cos + 0.15) / 0.25)
        self.ema_step_cos = ema_cos
        self.log2_damp = max(-2.5, min(0.0, self.log2_damp - 0.15 * g_down + 0.25 * g_up))
        coh = 2.0**self.log2_damp
        stiff = max(smoothstep01((0.18 - ema_fg) / 0.07), smoothstep01((0.60 - ema_fg) / 0.30) * g_down)
        s_osc = self.smoothing * smoothstep01((-0.35 - ema_cos) / 0.35) * (1.0 - stiff)
        return coh, stiff, s_osc

    def _step_core(self, active_idx, active_params, active_origs):
        rec, is_critic = self._active_record(), self.critic is not None
        step_sc, s_therm, is_simp, is_cond, gen_probe = self._record_controls(rec, is_critic)
        therm_sc = 1.0 if s_therm >= 0.9999 else s_therm / hypot(s_therm, 0.0061)
        pyth = self._two_obj_pyth() if (is_cond and self.direction_blend) else {}
        pairs, net_items, prior_items, tracked, dev = self._partition_params(step_sc * therm_sc, gen_probe, pyth)
        if dev is None:
            self.last_step_gain, self.last_probe_consumed = 1.0, False
            if rec is not None and not is_critic:
                rec._g_probe_cache = None
            return False
        pre_gain, g_mult, d_mult = self._resolve_modulations(is_critic, rec, dev)
        has_hist, synced, prior_off, pre_priors, norm_map, rank_map, gm_val, dm_val = self._sync_step_pack(
            pairs, prior_items, net_items, g_mult, d_mult, dev
        )
        coh, stiff, s_osc = self._update_coherence(has_hist, synced, self.ema_func_gain)
        self._finish_priors(pre_priors, synced, prior_off, s_osc)
        self._step_network(net_items, norm_map, rank_map, coh, gm_val, dm_val)
        spike = self._observe_step_rms(rec, is_critic, norm_map, net_items, gm_val, coh)
        run_probe = gen_probe and (spike or self.ema_func_gain < 0.98 or self.last_step_gain < 1.0)
        gain, used = self._finish_trust(
            rec, is_critic, run_probe, tracked, (pre_gain, step_sc, s_therm, is_simp), stiff
        )
        if self.direction_blend:
            self._apply_dir_blend(active_idx, active_params, active_origs)
        self.last_step_gain, self.last_probe_consumed = float(gain), used
        self.probe_consumptions += int(used)
        return True

    def _snapshot_protected(self):
        if not self.direction_blend or self._protected is None:
            return [], [], []
        all_p = self._parameters()
        idx = [i for i in range(len(all_p)) if any(grp[i] is not None for grp in self._protected)]
        params = [all_p[i] for i in idx]
        return idx, params, [p.detach().clone() for p in params]

    @torch.no_grad()
    def step(self, closure=None):
        """Perform one Axiom v7 optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self.direction_blend and (closure is not None or self._protected is None):
            self.abort_pending()
            raise ValueError("invalid")
        active_idx, active_params, active_origs = self._snapshot_protected()
        try:
            ran = self._step_core(active_idx, active_params, active_origs)
        finally:
            self.abort_pending()
        if ran and self.record is not None:
            self.record.record_step(self)
        return loss

    def __getstate__(self):
        return dict(self.__dict__)

    def state_dict(self):
        """Return schema-3 checkpoint state dict."""
        res = Optimizer.state_dict(self)
        srows = [
            rows.cpu()
            if (g["algorithm"] == "axiom_prior" and (rows := self.sampled_rows_for(g["params"][0])) is not None)
            else None
            for g in self.param_groups
        ]
        meta = {k: getattr(self, k) for k, *_ in _SCALARS} | {
            "schema": SCHEMA_VERSION,
            "family": self.family,
            "direction_blend": self.direction_blend,
            "ema_step_norm_init": bool(self.ema_step_norm_init),
            "prev_step_sketch": None if self._prev_sketch is None else self._prev_sketch.detach().cpu().tolist(),
            "sampled_rows": srows,
        }
        if self.direction_blend:
            meta["constraint_geometry"] = dict(
                stats=dict(self.constraint_geometry_stats),
                blend_stats=dict(self.direction_blend_stats),
                pending=_copy_pending(self._protected),
            )
        res["axiom_v7"] = meta
        if self.record is not None:
            res["regularizer"] = dict(
                optimizer_family=self.family, record=self.record.state_dict(), ema=None, guard=None
            )
        return res

    def _validate_cg(self, cg):
        _require_keys(cg, {"stats", "blend_stats", "pending"})
        _require_keys(cg["stats"], set(self.constraint_geometry_stats))
        _require_keys(cg["blend_stats"], set(self.direction_blend_stats))
        if (pending := cg["pending"]) is None:
            return
        params = self._parameters()
        _require(isinstance(pending, list) and 1 <= len(pending) <= 2)
        for group in pending:
            _require(isinstance(group, list) and len(group) == len(params))
            for tensor, param in zip(group, params):
                _require(tensor is None or (_tensor_finite(tensor) and tensor.shape == param.shape))

    def _validate_meta(self, meta):
        _require_keys(meta, set(_META_KEYS) | ({"constraint_geometry"} if self.direction_blend else set()))
        _require(
            type(meta["schema"]) is int
            and meta["schema"] == SCHEMA_VERSION
            and meta["family"] == self.family
            and type(meta["direction_blend"]) is bool
            and meta["direction_blend"] == self.direction_blend
            and type(meta["ema_step_norm_init"]) is bool
        )
        _require(isinstance(meta["sampled_rows"], list) and len(meta["sampled_rows"]) == len(self.param_groups))
        _require(all(_is_finite(meta[k], lo, hi, slo) for k, lo, hi, slo in _SCALARS))
        if (sketch := meta["prev_step_sketch"]) is not None:
            _require(isinstance(sketch, list) and len(sketch) == _SKETCH_DIM and all(_is_finite(x) for x in sketch))
        if self.direction_blend:
            self._validate_cg(meta["constraint_geometry"])

    @staticmethod
    def _validate_fp32_entry(key, tensor, shape):
        if key == "ns_u":
            exp_len = max(shape[0], shape[1]) if (shape is not None and len(shape) >= 2) else None
            _require(_tensor_finite(tensor) and tensor.ndim == 1 and (exp_len is None or tensor.shape[0] == exp_len))
            return
        _require(_tensor_finite(tensor) and (shape is None or tensor.shape == shape))

    @staticmethod
    def _validate_pstate(state_val, shape, beta1):
        _require(isinstance(state_val, dict) and "m_u" not in state_val)
        st = state_val.get("step", 0)
        _require(type(st) is int and st >= 0)
        _require("log2_init" not in state_val or type(state_val["log2_init"]) is bool)
        if beta1 == 0.0:
            _require("m_unit" not in state_val)
        _check_me_scalars(state_val)
        for key in _FP32_KEYS:
            if key in state_val:
                AxiomV7Optimizer._validate_fp32_entry(key, state_val[key], shape)

    def validate_state_dict(self, saved):
        """Fail-closed validation of schema-3 checkpoint state."""
        _require_keys(
            saved, {"state", "param_groups", "axiom_v7"} | ({"regularizer"} if self.record is not None else set())
        )
        self._validate_meta(saved["axiom_v7"])
        sgr, sst = saved["param_groups"], saved["state"]
        _require(isinstance(sgr, list) and len(sgr) == len(self.param_groups) and isinstance(sst, dict))
        pinfo = {}
        for cur_g, sav_g in zip(self.param_groups, sgr):
            _require(
                isinstance(sav_g, dict)
                and sav_g.get("role") == cur_g["role"]
                and sav_g.get("algorithm") == cur_g["algorithm"]
            )
            _require(len(sids := sav_g.get("params", ())) == len(cur_g["params"]))
            b1 = float(cur_g["betas"][0])
            for param, sid in zip(cur_g["params"], sids):
                pinfo[sid] = (param.shape, b1)
        for sid, state_val in sst.items():
            shp, b1 = pinfo.get(sid, (None, 0.0))
            self._validate_pstate(state_val, shp, b1)
        if self.record is not None:
            reg = saved["regularizer"]
            _require_keys(reg, {"optimizer_family", "record", "ema", "guard"})
            _require(reg["optimizer_family"] == self.family and reg["ema"] is None and reg["guard"] is None)
            copy(self.record).load_state_dict(reg["record"])

    def _restore_fp32(self, state_dict):
        for cur_g, sav_g in zip(self.param_groups, state_dict["param_groups"]):
            for param, sid in zip(cur_g["params"], sav_g["params"]):
                if state_val := state_dict["state"].get(sid):
                    for key in _FP32_KEYS:
                        if isinstance(t := state_val.get(key), torch.Tensor):
                            self.state[param][key] = t.detach().to(param.device, _F32).clone()

    def load_state_dict(self, state_dict):
        """Load validated schema-3 checkpoint preserving FP32 optimizer state."""
        self.validate_state_dict(state_dict)
        meta = state_dict["axiom_v7"]
        Optimizer.load_state_dict(self, {"state": state_dict["state"], "param_groups": state_dict["param_groups"]})
        self._restore_fp32(state_dict)
        self.clear_sampled_rows()
        for key, *_ in _SCALARS:
            setattr(self, key, float(meta[key]))
        self.ema_step_norm_init = bool(meta["ema_step_norm_init"])
        params = self._parameters()
        dev = params[0].device if params else torch.device("cpu")
        self._prev_sketch = (
            None if (sk := meta["prev_step_sketch"]) is None else torch.tensor(sk, dtype=_F32, device=dev)
        )
        self._reset_counts()
        for group, rows in zip(self.param_groups, meta["sampled_rows"]):
            if rows is not None and group["algorithm"] == "axiom_prior":
                self.set_sampled_rows(group["params"][0], rows)
        self._protected = None
        if self.direction_blend:
            cg = meta["constraint_geometry"]
            self.constraint_geometry_stats, self.direction_blend_stats = dict(cg["stats"]), dict(cg["blend_stats"])
            self._protected = _copy_pending(cg["pending"], params)
        if self.record is not None:
            self.record.load_state_dict(state_dict["regularizer"]["record"])
            self.record.restore_device_state(dev)


AxiomOptimizer = AxiomV7Optimizer

__all__ = [
    "AxiomOptimizer",
    "AxiomV7Optimizer",
    "collect_conv_layouts",
    "collect_fan_in_map",
    "fp32_tikhonov_ns_2d",
    "fp32_tikhonov_ns_batched",
    "mantissa_exponent_normalize",
    "zero_pinv_project_nonascent",
]
