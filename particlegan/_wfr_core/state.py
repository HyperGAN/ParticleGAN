"""WFR-Core L0/L1 schema-1 state, circular FIFO reservoir, weak refs & mask detection."""

from __future__ import annotations

from collections import namedtuple
from contextlib import contextmanager
import weakref

import torch
from torch import Tensor, nn

from .core_math import check_scalar

SCHEMA_VERSION, FORMULATION_ID, RESERVOIR_CAP = 1, "wfr_core", 512
_STATE_KEYS = frozenset({
    "schema", "formulation", "calls", "observed_steps", "chord_phase",
    "ema_data_scale", "res_cursor", "res_count", "res_x", "res_c", "res_m",
})
_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool)
CaptureRef = namedtuple("CaptureRef", "x_in cond record has_cont_cond parts", defaults=(None, None, False, None))
_MOD_REC, _MOD_SRC, _C_HOOKS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_IN_G_STEP: weakref.WeakSet = weakref.WeakSet()
def first_tensor_output(output):
    return output[0] if isinstance(output, (tuple, list)) and output else output
def format_logits_2d(logits: Tensor, batch_size: int) -> Tensor:
    return logits.reshape(batch_size, 1 if logits.ndim < 2 else -1)
def _is_batch(obj, batch_size: int) -> bool:
    return isinstance(obj, Tensor) and obj.ndim >= 1 and obj.shape[0] == batch_size
def _is_strict_binary_mask(x_obs: Tensor, mask: Tensor) -> bool:
    if x_obs.shape != mask.shape or x_obs.ndim != 2 or x_obs.shape[1] < 2 or not mask.is_floating_point():
        return False
    md, xd = mask.detach(), x_obs.detach()
    ms = md.sum()
    ok = ((md == 0.0) | (md == 1.0)).all() & (ms > 0.5) & (ms < float(md.numel()) - 0.5)
    return bool((ok & (((1.0 - md) * xd).abs().amax() <= 1e-6)).item())
def extract_masked_observation(x_in: Tensor, parts=None) -> tuple[Tensor | None, Tensor | None]:
    if parts is not None and len(parts) == 2:
        return (parts[0], parts[1]) if _is_strict_binary_mask(parts[0], parts[1]) else (None, None)
    if (parts is None or len(parts) == 1) and isinstance(x_in, Tensor) and x_in.ndim == 2:
        dim = x_in.shape[1]
        if dim >= 4 and (dim % 2) == 0 and _is_strict_binary_mask(x_in[:, : dim // 2], x_in[:, dim // 2 :]):
            return x_in[:, : dim // 2], x_in[:, dim // 2 :]
    return None, None

class WeakTensorMap:
    def __init__(self) -> None:
        self._m: dict[int, tuple[weakref.ref, object]] = {}
    def set(self, tensor: Tensor, value: object) -> None:
        key = id(tensor)
        self._m[key] = (
            weakref.ref(tensor, lambda ref: self._m.get(key, (None,))[0] is ref and self._m.pop(key, None)), value
        )
    def get(self, tensor, default=None):
        entry = self._m.get(id(tensor)) if isinstance(tensor, Tensor) else None
        return entry[1] if (entry is not None and entry[0]() is tensor) else default
_CAPTURES = WeakTensorMap()
def _unwrap_critic(module):
    inner = getattr(module, "critic", None)
    return inner if isinstance(inner, nn.Module) else module
def set_module_record(module: nn.Module, record: WFRCoreState) -> None:
    _MOD_REC[module] = record
def get_module_record(module) -> WFRCoreState | None:
    if not isinstance(module, nn.Module):
        return None
    for cand in (module, getattr(module, "critic", None), getattr(module, "base", None)):
        if isinstance(cand, nn.Module) and cand in _MOD_REC:
            return _MOD_REC[cand]
    return None
def get_wfr_core_record(obj) -> WFRCoreState | None:
    if obj is None or isinstance(obj, WFRCoreState):
        return obj
    if isinstance(obj, nn.Module):
        return get_module_record(obj)
    for attr in ("record", "wfr_record", "_wfr_record"):
        if isinstance(cand := getattr(obj, attr, None), WFRCoreState):
            return cand
    return None
@contextmanager
def wfr_g_step_context(critic: nn.Module):
    target = _unwrap_critic(critic)
    already = target in _IN_G_STEP
    if not already:
        _IN_G_STEP.add(target)
    try:
        yield
    finally:
        if not already:
            _IN_G_STEP.discard(target)
@contextmanager
def wfr_source_context(critic, source):
    target = _unwrap_critic(critic) if isinstance(critic, nn.Module) else None
    if target is None or target not in _MOD_REC:
        yield
        return
    prev = _MOD_SRC.get(target)
    _MOD_SRC[target] = source
    try:
        yield
    finally:
        _MOD_SRC.pop(target, None) if prev is None else _MOD_SRC.__setitem__(target, prev)
def _iter_arg_tensors(args, kwargs):
    for item in (*args, *(kwargs[k] for k in sorted(kwargs))):
        for val in (item if isinstance(item, (tuple, list)) else (item,)):
            if isinstance(val, Tensor):
                yield val
def _extract_inputs_parts(args, kwargs, batch_size: int):
    if not kwargs and len(args) == 1:
        x0 = args[0]
        ok = _is_batch(x0, batch_size) and x0.is_floating_point()
        return (x0, None, False, None) if ok else (None, None, False, None)
    fl, ds = [], []
    for val in _iter_arg_tensors(args, kwargs):
        if _is_batch(val, batch_size):
            if val.is_floating_point():
                fl.append(val)
            elif val.dtype in _INT_DTYPES:
                ds.append(val.detach().to(torch.int64).reshape(batch_size, -1))
    if not fl:
        return None, None, False, None
    cond = None if not ds else (ds[0] if len(ds) == 1 else torch.cat(ds, -1))
    if len(fl) > 1:
        parts = tuple(t.reshape(batch_size, -1) for t in fl)
        return torch.cat(parts, -1), cond, True, parts
    return fl[0], cond, False, None
def _has_nonleaf_grad(args, kwargs) -> bool:
    return any(t.grad_fn is not None for t in _iter_arg_tensors(args, kwargs))
def _record_capture(output, entry: CaptureRef) -> None:
    tgt = first_tensor_output(output)
    if _is_batch(tgt, entry.x_in.shape[0]):
        _CAPTURES.set(tgt, entry)
def lookup_wfr_capture(logits: Tensor, fallback_record: WFRCoreState | None = None) -> CaptureRef | None:
    entry = _CAPTURES.get(logits)
    if isinstance(entry, CaptureRef):
        return entry._replace(record=fallback_record) if (entry.record is None and fallback_record) else entry
    return None
def propagate_wfr_capture(src: Tensor, dst: Tensor) -> None:
    if (entry := _CAPTURES.get(src)) is not None:
        _CAPTURES.set(dst, entry)
def override_wfr_capture_input(output, x_clean: Tensor, *, critic, args=(), kwargs=None) -> None:
    rec = get_module_record(critic) if isinstance(critic, nn.Module) else None
    tgt = first_tensor_output(output)
    if rec is None or rec._in_penalty or not isinstance(tgt, Tensor) or tgt.ndim < 1:
        return
    x_in, cond, has_cont, parts = _extract_inputs_parts((x_clean, *args), kwargs or {}, int(tgt.shape[0]))
    if x_in is not None:
        _record_capture(output, CaptureRef(x_in, cond, rec, has_cont, parts))
def attach_wfr_critic_hook(critic: nn.Module, record: WFRCoreState) -> None:
    """Attach strictly training/G-step-gated read-only ref hook (zero eval-mode mutation)."""
    target = _unwrap_critic(critic)
    set_module_record(target, record)
    if critic is not target:
        set_module_record(critic, record)
    if target in _C_HOOKS:
        return
    def _hook(module: nn.Module, args, kwargs, output):
        if not torch.is_grad_enabled():
            return None
        if not module.training and module not in _IN_G_STEP and not _has_nonleaf_grad(args, kwargs):
            return None
        rec, tgt = _MOD_REC.get(module), first_tensor_output(output)
        if rec is None or rec._in_penalty or not isinstance(tgt, Tensor) or tgt.ndim < 1:
            return None
        src = _MOD_SRC.get(module)
        eff_args = (src, *args[1:]) if (src is not None and args) else args
        x_in, cond, has_cont, parts = _extract_inputs_parts(eff_args, kwargs or {}, int(tgt.shape[0]))
        if x_in is not None:
            _record_capture(output, CaptureRef(x_in, cond, rec, has_cont, parts))
        return None
    _C_HOOKS[target] = target.register_forward_hook(_hook, with_kwargs=True)
def bind_wfr_core_record(record: WFRCoreState, loss=None, prior_regularizer=None) -> None:
    if loss is not None:
        loss.record = record
    if prior_regularizer is not None and hasattr(prior_regularizer, "wfr_record"):
        prior_regularizer.wfr_record = record
def _write_ring(buf: Tensor | None, src: Tensor | None, cursor: int) -> None:
    if buf is None or src is None:
        return
    if (n_add := src.shape[0]) >= RESERVOIR_CAP:
        buf.copy_(src[-RESERVOIR_CAP:])
    elif (end := cursor + n_add) <= RESERVOIR_CAP:
        buf[cursor:end].copy_(src)
    else:
        first = RESERVOIR_CAP - cursor
        buf[cursor:].copy_(src[:first])
        buf[: n_add - first].copy_(src[first:])
def _validate_ring_tensor(val, name: str) -> None:
    if val is None:
        return
    if not isinstance(val, Tensor) or val.ndim != 2 or val.shape[0] != RESERVOIR_CAP:
        raise ValueError(f"invalid {name}")
    if val.is_floating_point() and not bool(torch.isfinite(val).all()):
        raise ValueError(f"nonfinite {name}")
def validate_wfr_state_dict(state: dict) -> dict:
    if not isinstance(state, dict) or set(state) != _STATE_KEYS:
        raise ValueError("incompatible WFRCoreState keys")
    if type(state["schema"]) is not int or state["schema"] != SCHEMA_VERSION or state["formulation"] != FORMULATION_ID:
        raise ValueError("incompatible WFRCoreState header")
    for k in ("calls", "observed_steps", "res_cursor", "res_count"):
        if type(state[k]) is not int or state[k] < 0:
            raise ValueError(f"invalid WFRCoreState {k}")
    if state["res_cursor"] >= RESERVOIR_CAP or state["res_count"] > RESERVOIR_CAP:
        raise ValueError("WFRCoreState reservoir bounds")
    check_scalar(state["chord_phase"], "chord_phase", lo=0.0, hi=1.0, strict_hi=True)
    check_scalar(state["ema_data_scale"], "ema_data_scale", lo=0.0, strict_lo=True)
    for k in ("res_x", "res_c", "res_m"):
        _validate_ring_tensor(state[k], k)
    if state["res_count"] > 0 and state["res_x"] is None:
        raise ValueError("res_count > 0 requires res_x")
    return state

class WFRCoreState:
    """Clock-free schema-1 state with circular FIFO real reservoir (R=512)."""
    SCHEMA = SCHEMA_VERSION
    validate_state_dict = staticmethod(validate_wfr_state_dict)
    def __init__(self) -> None:
        self.calls = self.observed_steps = self.res_cursor = self.res_count = 0
        self.chord_phase, self.ema_data_scale = 0.0, 1.0
        self.res_x = self.res_c = self.res_m = None
        self._in_penalty = self._in_probe = self._in_protected_probe = False
        self._last_real_ref: CaptureRef | None = None
    def _ensure_ring(self, buf: Tensor | None, src: Tensor | None, dev: torch.device) -> tuple[Tensor | None, bool]:
        if src is None or (buf is not None and buf.shape[1] == src.shape[1] and buf.device == dev):
            return buf, False
        return torch.zeros((RESERVOIR_CAP, src.shape[1]), device=dev, dtype=torch.float32), True
    @torch.no_grad()
    def push_reservoir(self, x_flat: Tensor, *, cond: Tensor | None = None, mask: Tensor | None = None) -> None:
        if x_flat.ndim != 2 or x_flat.shape[0] == 0 or x_flat.shape[1] > 64:
            return
        xf = torch.nan_to_num(x_flat.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
        cf = None if cond is None else cond.detach().float().reshape(xf.shape[0], -1)
        cf = None if (cf is not None and cf.shape[1] > 64) else cf
        mf = None if mask is None else mask.detach().float().reshape(xf.shape[0], -1)
        self.res_x, r1 = self._ensure_ring(self.res_x, xf, xf.device)
        self.res_c, r2 = self._ensure_ring(None if r1 else self.res_c, cf, xf.device)
        self.res_m, r3 = self._ensure_ring(None if r1 else self.res_m, mf, xf.device)
        if r1 or r2 or r3:
            self.res_cursor = self.res_count = 0
        _write_ring(self.res_x, xf, self.res_cursor)
        _write_ring(self.res_c, cf, self.res_cursor)
        _write_ring(self.res_m, mf, self.res_cursor)
        n_add = xf.shape[0]
        self.res_cursor = 0 if n_add >= RESERVOIR_CAP else (self.res_cursor + n_add) % RESERVOIR_CAP
        self.res_count = min(RESERVOIR_CAP, self.res_count + n_add)
    def get_reservoir(self, device: torch.device) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        if self.res_count == 0 or self.res_x is None:
            return None, None, None
        n = self.res_count
        return (self.res_x[:n].to(device), None if self.res_c is None else self.res_c[:n].to(device),
                None if self.res_m is None else self.res_m[:n].to(device))
    def observe_step(self) -> None:
        self.observed_steps += 1
    def state_dict(self) -> dict:
        cp = lambda t: None if t is None else t.detach().cpu().clone()
        return {
            "schema": SCHEMA_VERSION, "formulation": FORMULATION_ID,
            "calls": int(self.calls), "observed_steps": int(self.observed_steps),
            "chord_phase": float(self.chord_phase), "ema_data_scale": float(self.ema_data_scale),
            "res_cursor": int(self.res_cursor), "res_count": int(self.res_count),
            "res_x": cp(self.res_x), "res_c": cp(self.res_c), "res_m": cp(self.res_m),
        }
    def load_state_dict(self, state: dict) -> None:
        validate_wfr_state_dict(state)
        self.calls, self.observed_steps = int(state["calls"]), int(state["observed_steps"])
        self.chord_phase, self.ema_data_scale = float(state["chord_phase"]), float(state["ema_data_scale"])
        self.res_cursor, self.res_count = int(state["res_cursor"]), int(state["res_count"])
        for k in ("res_x", "res_c", "res_m"):
            setattr(self, k, None if state[k] is None else state[k].detach().clone())
        self._last_real_ref = None
    def restore_device_state(self, device: torch.device) -> None:
        for attr in ("res_x", "res_c", "res_m"):
            if (val := getattr(self, attr)) is not None:
                setattr(self, attr, val.to(device))

__all__ = [
    "CaptureRef", "FORMULATION_ID", "RESERVOIR_CAP", "SCHEMA_VERSION", "WFRCoreState", "WeakTensorMap",
    "attach_wfr_critic_hook", "bind_wfr_core_record", "extract_masked_observation", "first_tensor_output",
    "format_logits_2d", "get_module_record", "get_wfr_core_record", "lookup_wfr_capture",
    "override_wfr_capture_input", "propagate_wfr_capture", "set_module_record", "validate_wfr_state_dict",
    "wfr_g_step_context", "wfr_source_context",
]
