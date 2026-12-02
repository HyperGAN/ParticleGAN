"""WFR-Core L1 Law-4/5 ME-Adam optimizer (fused _foreach_*, 4B/8B/param, 3 §6.4 fixes)."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from .core_math import check_scalar, fp32_quintic_polar_2d, me_log2_rms, solve_nonascent_multipliers
from .state import FORMULATION_ID, SCHEMA_VERSION, validate_wfr_state_dict

_F32, _F64, _LONG = torch.float32, torch.float64, torch.long
_ROLES = frozenset({"generator", "encoder", "router", "noise", "critic", "prior", "table"})
_META_KEYS = frozenset({"schema", "family", "direction_blend", "smoothing", "sampled_rows"})
def _require(ok: bool, msg: str = "invalid WFRCoreOptimizer state") -> None:
    if not ok:
        raise ValueError(msg)
def _is_loss(val) -> bool:
    return isinstance(val, Tensor) and val.ndim == 0 and bool(val.requires_grad)
def _ldexp_shift(tensor: Tensor, neg_log2: float) -> Tensor:
    exp_i = int(math.floor(neg_log2))
    h1, h2 = tensor.new_tensor(exp_i // 2, dtype=torch.int32), tensor.new_tensor(exp_i - exp_i // 2, dtype=torch.int32)
    return torch.ldexp(torch.ldexp(tensor, h1), h2) * (2.0 ** (neg_log2 - float(exp_i)))
def _mask_rows(grad: Tensor, rows: Tensor) -> Tensor:
    hit = grad.new_zeros((grad.shape[0],), dtype=_F32)
    hit.index_add_(0, rows, rows.new_ones((rows.shape[0],), dtype=_F32))
    return torch.where(hit.gt(0.0).view(-1, *([1] * (grad.ndim - 1))), grad, grad.new_zeros(()))
def _dot_pair(a_list: list[Tensor | None], b_list: list[Tensor | None]) -> float:
    return sum(float((a.float() * b.float()).sum()) for a, b in zip(a_list, b_list) if a is not None and b is not None)
def _reachable_ids(loss: Tensor, param_ids: set[int]) -> set[int]:
    touched, seen, stack = set(), set(), [getattr(loss, "grad_fn", None)]
    while stack:
        if (node := stack.pop()) is None or id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(var := getattr(node, "variable", None), Tensor) and id(var) in param_ids:
            touched.add(id(var))
        stack.extend(nxt for nxt, _ in getattr(node, "next_functions", ()))
    return touched
def _extract_conv_fans(modules) -> dict[int, tuple[float, float, bool]]:
    fans: dict[int, tuple[float, float, bool]] = {}
    for root in modules:
        for mod in (() if root is None else root.modules()):
            if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)):
                ka = float(mod.kernel_size[0] * mod.kernel_size[1])
                fin, fout = float(mod.in_channels // mod.groups) * ka, float(mod.out_channels // mod.groups) * ka
                fans[id(mod.weight)] = (fin, fout, mod.kernel_size == (1, 1) and mod.groups == 1)
    return fans
def _default_fan_avg(param: Tensor) -> tuple[float, bool]:
    if param.ndim == 2:
        return 0.5 * float(param.shape[0] + param.shape[1]), True
    if param.ndim == 4:
        ka = float(param.shape[2] * param.shape[3])
        return 0.5 * float(param.shape[1] + param.shape[0]) * ka, (param.shape[2] == 1 and param.shape[3] == 1)
    return 0.5 * (float(param.numel()) / max(1.0, float(param.shape[0])) + float(param.shape[0])), False
def _validate_param_state(st: dict, param: Tensor, beta1: float) -> None:
    _require(isinstance(st, dict), "param state must be dict")
    if not st:
        return
    expected = {"step", "log2_ref", "v_unit"} | ({"m_unit"} if beta1 > 0.0 else set())
    _require(set(st) == expected and type(st["step"]) is int and st["step"] >= 1, "param state mismatch")
    lref, vu = st["log2_ref"], st["v_unit"]
    _require(isinstance(lref, Tensor) and lref.ndim == 0 and lref.dtype == _F64 and bool(torch.isfinite(lref).all()))
    _require(isinstance(vu, Tensor) and vu.shape == param.shape and vu.dtype == _F32)
    _require(bool(torch.isfinite(vu).all()) and bool((vu >= 0.0).all()))
    if beta1 > 0.0:
        mu = st["m_unit"]
        ok_m = isinstance(mu, Tensor) and mu.shape == param.shape and mu.dtype == _F32
        _require(ok_m and bool(torch.isfinite(mu).all()))
def _validate_pending(pending, params: list[Tensor]) -> None:
    if pending is None:
        return
    _require(isinstance(pending, list) and 1 <= len(pending) <= 2)
    for grp in pending:
        _require(isinstance(grp, list) and len(grp) == len(params))
        for t, p in zip(grp, params):
            _require(t is None or (isinstance(t, Tensor) and t.shape == p.shape and bool(torch.isfinite(t).all())))
def _apply_nonascent_proj(deltas: list[Tensor | None], norms: list[list[Tensor | None]], lam: Tensor) -> None:
    for i, grp in enumerate(norms):
        if (w := float(lam[i])) > 0.0:
            for d, ni in zip(deltas, grp):
                if d is not None and ni is not None:
                    d.sub_(ni, alpha=w)
def _apply_param_deltas(params: list[Tensor], deltas: list[Tensor | None]) -> None:
    upd_p, upd_d = [], []
    for p, d in zip(params, deltas):
        if d is not None:
            upd_p.append(p)
            upd_d.append(d.to(p.dtype))
    if upd_p:
        torch._foreach_add_(upd_p, upd_d)

def _get_buf(t: Tensor, rows: Tensor | None) -> Tensor:
    return t if rows is None else t.index_select(0, rows)
def _set_buf(st: dict, key: str, p: Tensor, rows: Tensor | None, val: Tensor) -> None:
    if rows is None:
        st[key] = val
    else:
        st.setdefault(key, torch.zeros_like(p, dtype=_F32)).index_copy_(0, rows, val)
def _rescale_ref(st: dict, log2_g: float, b1: float, sparse: bool) -> None:
    shift = max(-1.0, min(0.5, log2_g - float(st["log2_ref"])))
    if shift == 0.0:
        return
    st["log2_ref"], s1 = float(st["log2_ref"]) + shift, 2.0 ** (-shift)
    st["v_unit"].mul_(s1 * s1).clamp_(0.0 if sparse else 1e-30, 1e30)
    if b1 > 0.0:
        st["m_unit"].mul_(s1).clamp_(-1e15, 1e15)

class WFRCoreOptimizer(Optimizer):
    """Fused Mantissa-Exponent Adam with spike immunity, cold-coord floor & Glorot-depth scaling."""
    SCHEMA = SCHEMA_VERSION
    ema_critic = anchor = guard = latent_damping = latent_history = direct_response = direct_history = None
    def __init__(self, params, *, lr=3e-4, betas=(0.5, 0.999), eps=1e-8, weight_decay=0.0, smoothing=0.0,
                 direction_blend=False, critic=None, record=None, amsgrad=False, **extra) -> None:
        del extra
        defaults = dict(
            lr=check_scalar(lr, "lr", lo=0.0, strict_lo=True),
            betas=(check_scalar(betas[0], "beta1", lo=0.0, hi=1.0, strict_hi=True),
                   check_scalar(betas[1], "beta2", lo=0.0, hi=1.0, strict_hi=True)),
            eps=check_scalar(eps, "eps", lo=0.0, strict_lo=True),
            weight_decay=check_scalar(weight_decay, "weight_decay", lo=0.0),
            amsgrad=bool(amsgrad), role="critic" if critic is not None else "generator",
        )
        super().__init__(params, defaults)
        for g in self.param_groups:
            role = g.get("role", g.get("forge_role", defaults["role"]))
            _require(role in _ROLES, f"unknown role {role}")
            g["role"] = role
            g["algorithm"] = "wfr_prior" if role in ("prior", "table") else "wfr_core"
            g.setdefault("sampled_rows_required", role in ("prior", "table"))
        self.family, self.smoothing = FORMULATION_ID, check_scalar(smoothing, "smoothing", lo=0.0)
        self.direction_blend = bool(direction_blend)
        self.critic, self.record = critic, record
        self._conv_layouts, self._sampled_rows, self._protected = {}, {}, None
        self.constraint_geometry_stats = dict(steps=0, projected_steps=0)
        self._layer_depth = max(1, sum(
            1 for g in self.param_groups if g["role"] not in ("prior", "table") for p in g["params"] if p.ndim >= 2
        ))
    def bind_module_layouts(self, modules) -> None:
        self._conv_layouts.update(_extract_conv_fans(modules))
    def _parameters(self) -> list[Tensor]:
        return [p for g in self.param_groups for p in g["params"]]
    def _op_scale(self, param: Tensor, role: str) -> tuple[float, bool]:
        if role in ("prior", "table"):
            return 1.0, False
        depth_sc = 1.0 / math.sqrt(max(1.0, float(self._layer_depth) / 4.0))
        if param.ndim < 2:
            return depth_sc, False
        lay = self._conv_layouts.get(id(param))
        fan_avg, is_1x1 = (0.5 * (lay[0] + lay[1]), lay[2]) if lay is not None else _default_fan_avg(param)
        return min(1.5, max(0.45, math.sqrt(512.0 / max(1.0, fan_avg)))) * depth_sc, (param.ndim == 2 or is_1x1)
    def set_sampled_rows(self, param: Tensor, rows) -> None:
        row_t = torch.as_tensor(rows).reshape(-1).to(param.device, _LONG)
        if row_t.device.type == "cpu" and row_t.numel():
            _require(not bool((row_t < 0).any()) and not bool((row_t >= len(param)).any()), "sampled rows OOB")
        prev = self._sampled_rows.get(param)
        self._sampled_rows[param] = row_t if prev is None else torch.cat((prev, row_t))
    def sampled_rows_for(self, param: Tensor) -> Tensor | None:
        rows = self._sampled_rows.get(param)
        return None if rows is None else torch.unique(rows, sorted=True).detach().clone()
    def clear_sampled_rows(self) -> None:
        self._sampled_rows.clear()
    def abort_pending(self) -> None:
        self._protected = None
        self._sampled_rows.clear()
    def _collect_grads(self, only_ids: set[int] | None = None) -> list[Tensor | None]:
        out: list[Tensor | None] = []
        for g in self.param_groups:
            is_p = g["role"] in ("prior", "table")
            for p in g["params"]:
                if only_ids is not None and id(p) not in only_ids:
                    out.append(None)
                    continue
                gr = None if p.grad is None else p.grad.detach().clone()
                masked = gr is not None and is_p and p in self._sampled_rows
                out.append(_mask_rows(gr, self._sampled_rows[p]) if masked else gr)
        return out
    def bind_protected_losses(self, losses, *, protected_evaluator=None) -> None:
        del protected_evaluator
        if not self.direction_blend:
            return
        loss_t = tuple(losses)
        _require(self._protected is None and 1 <= len(loss_t) <= 2 and all(_is_loss(x) for x in loss_t))
        params, normals = self._parameters(), []
        trainable = [p for p in params if p.requires_grad]
        saved = [None if p.grad is None else p.grad.detach().clone() for p in params]
        try:
            for lk in loss_t:
                for p in params:
                    p.grad = None
                if trainable:
                    lk.backward(retain_graph=True, inputs=trainable)
                normals.append(self._collect_grads())
        finally:
            for p, gr in zip(params, saved):
                p.grad = gr
        self._protected = normals
    def backward_with_protected(self, loss_gan: Tensor, aux_loss: Tensor | None = None) -> None:
        _require(_is_loss(loss_gan) and self._protected is None)
        if not self.direction_blend or not _is_loss(aux_loss):
            (loss_gan if aux_loss is None else (loss_gan + aux_loss)).backward()
            return
        touched = _reachable_ids(aux_loss, {id(p) for p in self._parameters()})
        loss_gan.backward(retain_graph=False)
        self._protected = [self._collect_grads(only_ids=touched)] if touched else None
        aux_loss.backward()
    def _fallback_moments(self, st: dict, p: Tensor, gf: Tensor, log2_g: float, active: bool, b1: float, b2: float,
                          rows: Tensor | None):
        if "v_unit" not in st:
            if not active:
                return None
            st["step"], st["log2_ref"] = 1, log2_g
            g_eff = _ldexp_shift(gf, -log2_g)
            _set_buf(st, "v_unit", p, rows, (1.0 - b2) * g_eff.square())
            if b1 > 0.0:
                _set_buf(st, "m_unit", p, rows, (1.0 - b1) * g_eff)
            return g_eff
        st["step"] += 1
        if rows is not None and not active:
            return None
        g_tilde = _ldexp_shift(gf, -float(st["log2_ref"])) if active else gf.new_zeros(gf.shape)
        r_rms = g_tilde.square().mean().sqrt()
        inv_r, one = r_rms.clamp_min(1e-30).reciprocal(), r_rms.new_ones(())
        g_eff = g_tilde * torch.where(r_rms > 4.0, 4.0 * inv_r, one)
        g_v = g_tilde * torch.where(r_rms > 4.0, 2.0 * inv_r, one)
        _set_buf(st, "v_unit", p, rows, _get_buf(st["v_unit"], rows).mul(b2).addcmul(g_v, g_v, value=1.0 - b2))
        if b1 > 0.0:
            _set_buf(st, "m_unit", p, rows, _get_buf(st["m_unit"], rows).mul(b1).add(g_eff, alpha=1.0 - b1))
        return g_eff
    def _scale_fallback_upd(self, p: Tensor, group: dict, upd: Tensor, rows: Tensor | None) -> Tensor:
        op_sc, polar_ok = self._op_scale(p, group["role"])
        if self.smoothing > 0.0 and self._layer_depth >= 8 and polar_ok:
            upd = self._maybe_polar(upd)
        if group["weight_decay"] > 0.0 and group["role"] not in ("prior", "table") and p.ndim >= 2:
            upd = upd + group["weight_decay"] * p.detach().float()
        scaled = (-group["lr"] * op_sc) * upd
        return scaled if rows is None else torch.zeros_like(p, dtype=_F32).index_copy_(0, rows, scaled)
    def _compute_fallback_delta(self, p: Tensor, grad: Tensor, group: dict) -> Tensor | None:
        is_sp = group["role"] in ("prior", "table") and p in self._sampled_rows
        rows = torch.unique(self._sampled_rows[p]) if is_sp else None
        if rows is not None and rows.numel() == 0:
            return None
        gf = _get_buf(grad.float(), rows)
        l2g, act = me_log2_rms(gf)
        log2_g, active_f = torch.stack((l2g, act.to(_F64))).tolist()
        st, (b1, b2) = self.state[p], group["betas"]
        if (g_eff := self._fallback_moments(st, p, gf, log2_g, active_f > 0.5, b1, b2, rows)) is None:
            return None
        step_n = st["step"]
        t_eff = float(step_n) if rows is None else 1.0 + float(step_n - 1) * (rows.numel() / max(1, p.shape[0]))
        v_hat = _get_buf(st["v_unit"], rows) / (1.0 - (b2**t_eff))
        v_floor = (0.05 * v_hat.mean()).clamp_min(1e-30)
        num = (_get_buf(st["m_unit"], rows) / (1.0 - (b1**t_eff))) if b1 > 0.0 else g_eff
        upd = num / (torch.maximum(v_hat, v_floor).sqrt() + group["eps"])
        if step_n > 1 and active_f > 0.5:
            _rescale_ref(st, log2_g, b1, rows is not None)
        return self._scale_fallback_upd(p, group, upd, rows)
    def _collect_fast_meta(self, items: list):
        cols = tuple([] for _ in range(12))
        m_cols = tuple([] for _ in range(5))
        for pos, (_slot, p, gr, g, g_rms, v_l1_new) in enumerate(items):
            st, (b1, b2) = self.state[p], g["betas"]
            st["step"] += 1
            lref, sc_in = float(st["log2_ref"]), 2.0 ** (-float(st["log2_ref"]))
            r_rms = g_rms * sc_in
            is_sp = r_rms > 4.0
            shift = max(-1.0, min(0.5, math.log2(g_rms) - lref))
            st["log2_ref"], s1 = lref + shift, 2.0 ** (-shift)
            bc2 = 1.0 - (b2 ** st["step"])
            row = (p, gr, st["v_unit"], sc_in * (4.0 / r_rms if is_sp else 1.0), (0.25 if is_sp else 1.0) * (1.0 - b2),
                   b2, bc2, max(1e-30, 0.05 * v_l1_new / (p.numel() * bc2)), g["eps"],
                   -g["lr"] * self._op_scale(p, g["role"])[0], s1, s1 * s1)
            for dst, val in zip(cols, row):
                dst.append(val)
            if b1 > 0.0:
                for dst, val in zip(m_cols, (pos, st["m_unit"], b1, 1.0 - b1, 1.0 - (b1 ** st["step"]))):
                    dst.append(val)
        return cols, m_cols
    def _foreach_fast_deltas(self, items: list, *, inplace: bool = False) -> list[tuple[int, Tensor]]:
        main, (m_idx, m_l, b1_l, one_m_b1, bc1_l) = self._collect_fast_meta(items)
        p_l, grads, v_l, sc_g, v_sc, b2_l, bc2_l, v_fl, eps_l, neg_lr, s1_l, s2_l = main
        g_eff = torch._foreach_mul(grads, sc_g)
        torch._foreach_mul_(v_l, b2_l)
        torch._foreach_addcmul_(v_l, g_eff, g_eff, v_sc)
        denom = torch._foreach_div(v_l, bc2_l)
        torch._foreach_clamp_min_(denom, v_fl)
        torch._foreach_sqrt_(denom)
        torch._foreach_add_(denom, eps_l)
        nums = list(g_eff)
        if m_l:
            torch._foreach_mul_(m_l, b1_l)
            torch._foreach_add_(m_l, torch._foreach_mul([g_eff[i] for i in m_idx], one_m_b1))
            for idx_m, mh in zip(m_idx, torch._foreach_div(m_l, bc1_l)):
                nums[idx_m] = mh
            torch._foreach_mul_(m_l, [s1_l[i] for i in m_idx])
        torch._foreach_mul_(v_l, s2_l)
        torch._foreach_clamp_min_(v_l, 1e-30)
        torch._foreach_clamp_max_(v_l, 1e30)
        if inplace:
            torch._foreach_addcdiv_(p_l, nums, denom, neg_lr)
            return []
        deltas = torch._foreach_div(nums, denom)
        torch._foreach_mul_(deltas, neg_lr)
        return [(it[0], d) for it, d in zip(items, deltas)]
    def _maybe_polar(self, upd: Tensor) -> Tensor:
        if upd.ndim == 2 and min(upd.shape) >= 4:
            return fp32_quintic_polar_2d(upd, rel_smooth=self.smoothing)
        if upd.ndim == 4 and upd.shape[2] == 1 and upd.shape[3] == 1 and min(upd.shape[0], upd.shape[1]) >= 4:
            mat = upd.reshape(upd.shape[0], upd.shape[1])
            return fp32_quintic_polar_2d(mat, rel_smooth=self.smoothing).reshape_as(upd)
        return upd
    def _project_nonascent(self, deltas: list[Tensor | None]) -> None:
        norms = []
        for grp in self._protected or ():
            sq = _dot_pair(grp, [g if d is not None else None for g, d in zip(grp, deltas)])
            if sq > 1e-24:
                inv_n = 1.0 / math.sqrt(sq)
                norms.append([None if g is None else g.float() * inv_n for g in grp])
        if not norms:
            return
        m = len(norms)
        gram = torch.zeros((m, m), dtype=_F64)
        dots = torch.tensor([_dot_pair(n, deltas) for n in norms], dtype=_F64)
        for i in range(m):
            for j in range(i, m):
                gram[i, j] = gram[j, i] = _dot_pair(norms[i], norms[j])
        lam = solve_nonascent_multipliers(gram, dots)
        self.constraint_geometry_stats["steps"] += 1
        if bool((lam > 0.0).any()):
            self.constraint_geometry_stats["projected_steps"] += 1
            _apply_nonascent_proj(deltas, norms, lam)
    def _needs_polar(self, p: Tensor, role: str) -> bool:
        if self.smoothing <= 0.0 or self._layer_depth < 8 or not self._op_scale(p, role)[1]:
            return False
        return (p.ndim == 2 and min(p.shape) >= 4) or (
            p.ndim == 4 and p.shape[2] == 1 and p.shape[3] == 1 and min(p.shape[0], p.shape[1]) >= 4
        )
    def _is_fast(self, p: Tensor, gr: Tensor, g: dict) -> bool:
        is_sp_p = g["role"] in ("prior", "table") and p in self._sampled_rows
        ok_dt = p.dtype == _F32 and gr.dtype == _F32 and g["weight_decay"] == 0.0
        return not is_sp_p and not self._needs_polar(p, g["role"]) and ok_dt and "v_unit" in self.state[p]
    def _split_fast_slow(self, active: list) -> tuple[list, list]:
        f32_ok, g_list, v_list, slow = [], [], [], []
        for it in active:
            if self._is_fast(it[1], it[2], it[3]):
                f32_ok.append(it)
                g_list.append(it[2])
                v_list.append(self.state[it[1]]["v_unit"])
            else:
                slow.append(it)
        if f32_ok:
            vals = torch.stack((*torch._foreach_norm(g_list), *torch._foreach_norm(v_list, ord=1))).tolist()
            n, fast = len(f32_ok), []
            for it, nm, vl1 in zip(f32_ok, vals[:n], vals[n:]):
                g_rms = nm / math.sqrt(float(it[1].numel())) if math.isfinite(nm) else 0.0
                if 1e-15 < g_rms < 1e15:
                    b2, sc_in = it[3]["betas"][1], 2.0 ** (-float(self.state[it[1]]["log2_ref"]))
                    sv = sc_in * (2.0 / (g_rms * sc_in) if (g_rms * sc_in) > 4.0 else 1.0)
                    fast.append((*it, g_rms, b2 * vl1 + (1.0 - b2) * (sv * nm) ** 2))
                else:
                    slow.append(it)
            return fast, slow
        return [], slow
    def _gather_active(self) -> tuple[list[Tensor], list]:
        params, active = [], []
        for g in self.param_groups:
            is_p = g["role"] in ("prior", "table")
            for p in g["params"]:
                slot = len(params)
                params.append(p)
                if p.grad is not None:
                    gr = p.grad.detach()
                    gr = _mask_rows(gr, self._sampled_rows[p]) if (is_p and p in self._sampled_rows) else gr
                    active.append((slot, p, gr, g))
        return params, active
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        params, active = self._gather_active()
        deltas: list[Tensor | None] = [None] * len(params)
        try:
            fast, slow = self._split_fast_slow(active) if active else ([], [])
            need_proj = self.direction_blend and self._protected is not None
            for slot, d in (self._foreach_fast_deltas(fast, inplace=not need_proj) if fast else ()):
                deltas[slot] = d
            for slot, p, gr, g in slow:
                deltas[slot] = self._compute_fallback_delta(p, gr, g)
            if need_proj:
                self._project_nonascent(deltas)
            _apply_param_deltas(params, deltas)
            if self.record is not None:
                self.record.observe_step()
        finally:
            self.abort_pending()
        return loss
    def __getstate__(self):
        return dict(self.__dict__)
    def state_dict(self) -> dict:
        base = super().state_dict()
        state_out = {
            idx: {k: (torch.tensor(float(v), dtype=_F64) if k == "log2_ref"
                      else (v.detach().cpu().clone() if isinstance(v, Tensor) else v)) for k, v in st.items()}
            for idx, st in base["state"].items()
        }
        srows = [
            None if (g["role"] not in ("prior", "table") or not g["params"]) else (
                None if (r := self.sampled_rows_for(g["params"][0])) is None else r.cpu()
            ) for g in self.param_groups
        ]
        meta = {"schema": SCHEMA_VERSION, "family": self.family, "direction_blend": self.direction_blend,
                "smoothing": self.smoothing, "sampled_rows": srows}
        if self.direction_blend:
            pend = None if self._protected is None else [
                [None if t is None else t.detach().cpu().clone() for t in grp] for grp in self._protected
            ]
            meta["constraint_geometry"] = {"stats": dict(self.constraint_geometry_stats), "pending": pend}
        out = {"state": state_out, "param_groups": base["param_groups"], "wfr_core": meta}
        if self.record is not None:
            out["regularizer"] = {"optimizer_family": self.family, "record": self.record.state_dict(),
                                  "ema": None, "guard": None}
        return out
    def _validate_meta(self, meta: dict) -> None:
        exp_meta = _META_KEYS | ({"constraint_geometry"} if self.direction_blend else set())
        _require(isinstance(meta, dict) and set(meta) == exp_meta and type(meta["schema"]) is int)
        _require(meta["schema"] == SCHEMA_VERSION and meta["family"] == self.family)
        _require(meta["direction_blend"] is self.direction_blend)
        check_scalar(meta["smoothing"], "smoothing", lo=0.0)
        _require(isinstance(meta["sampled_rows"], list) and len(meta["sampled_rows"]) == len(self.param_groups))
        if self.direction_blend:
            cg = meta["constraint_geometry"]
            _require(isinstance(cg, dict) and set(cg) == {"stats", "pending"})
            _validate_pending(cg["pending"], self._parameters())
    def validate_state_dict(self, state: dict) -> None:
        _require(isinstance(state, dict), "state must be dict")
        exp_top = {"state", "param_groups", "wfr_core"} | ({"regularizer"} if self.record is not None else set())
        _require(set(state) == exp_top, "unexpected state keys")
        self._validate_meta(state["wfr_core"])
        _require(isinstance(state["param_groups"], list) and len(state["param_groups"]) == len(self.param_groups))
        idx_meta = [(p, gl["betas"][0]) for gl, gs in zip(self.param_groups, state["param_groups"])
                    for p in gl["params"] if len(gl["params"]) == len(gs["params"])]
        _require(len(idx_meta) == len(self._parameters()), "group param count mismatch")
        for pid, st in state["state"].items():
            _require(type(pid) is int and 0 <= pid < len(idx_meta), "invalid param id")
            _validate_param_state(st, *idx_meta[pid])
        if self.record is not None:
            reg = state["regularizer"]
            _require(isinstance(reg, dict) and set(reg) == {"optimizer_family", "record", "ema", "guard"})
            _require(reg["optimizer_family"] == self.family and reg["ema"] is None and reg["guard"] is None)
            validate_wfr_state_dict(reg["record"])
    def _restore_param_states(self, saved_state: dict, params: list[Tensor]) -> None:
        new_state = {
            params[pid]: {k: (float(v.item()) if k == "log2_ref" else (
                v.detach().to(device=params[pid].device, dtype=_F32).clone() if isinstance(v, Tensor) else v
            )) for k, v in st.items()}
            for pid, st in saved_state.items()
        }
        self.state.clear()
        self.state.update(new_state)
    def _restore_meta(self, meta: dict, params: list[Tensor]) -> None:
        self.smoothing = float(meta["smoothing"])
        self._sampled_rows.clear()
        for gl, rs in zip(self.param_groups, meta["sampled_rows"]):
            if rs is not None and gl["params"]:
                self._sampled_rows[gl["params"][0]] = rs.detach().to(device=gl["params"][0].device, dtype=_LONG).clone()
        if self.direction_blend:
            cg = meta["constraint_geometry"]
            self.constraint_geometry_stats = dict(cg["stats"])
            self._protected = None if cg["pending"] is None else [
                [None if t is None else t.detach().to(device=p.device, dtype=p.dtype).clone()
                 for t, p in zip(grp, params)] for grp in cg["pending"]
            ]
    def load_state_dict(self, state: dict) -> None:
        self.validate_state_dict(state)
        params = self._parameters()
        self._restore_param_states(state["state"], params)
        for gl, gs in zip(self.param_groups, state["param_groups"]):
            gl.update({k: v for k, v in gs.items() if k != "params"})
        self._restore_meta(state["wfr_core"], params)
        if self.record is not None:
            self.record.load_state_dict(state["regularizer"]["record"])
            if params:
                self.record.restore_device_state(params[0].device)

__all__ = ["WFRCoreOptimizer"]
