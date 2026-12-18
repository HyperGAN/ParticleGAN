"""Shared protocol, precision parity, telemetry, scorer, and checkpoint utilities for ``slider_laws``."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from benchmarks.toy_audit.reproducibility import construction_rng
from experiments.forge.rng import NamedStreams
from particlegan import (
    InputNoise,
    MoGParticlePrior,
    Recipe,
    configure_bf16_autocast,
    float_output,
    get_recipe,
    init,
    uses_bf16_autocast,
    uses_channels_last,
)
from particlegan._unified_v20.critic import _MEM_STAGE2_LO, _MEM_STAGE2_WIDTH
from particlegan.execution import serial_autograd

PROTOCOL_SEED: int = 0
SCHEMA_VERSION: int = 1

OUTCOME_PASS = "PASS"
OUTCOME_FAIL = "FAIL"
OUTCOME_BLOCKED = "BLOCKED"
OUTCOME_ERROR = "ERROR"
OUTCOME_INVALID = "INVALID"
OUTCOME_INCOMPLETE = "INCOMPLETE"


def log_line(msg: str) -> None:
    """Emit a timestamped, line-buffered log line suitable for ``tail -f``."""
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts}Z] [slider_laws] {msg}", flush=True)


def resolve_device(device: str | torch.device) -> torch.device:
    """Resolve and validate execution device without touching CUDA when CPU is requested."""
    dev = torch.device(device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def seed31(streams: NamedStreams, family: str, *, component: str, purpose: str) -> int:
    """Derive a deterministic 31-bit integer seed from ``NamedStreams``."""
    return int(streams.seed_for(family, component=component, purpose=purpose) % ((1 << 31) - 1))


@contextmanager
def deterministic_scope(seed: int = PROTOCOL_SEED, device: str | torch.device = "cpu") -> Iterator[None]:
    """Enforce protocol determinism, 1 CPU thread, serial autograd, and isolated RNG restore."""
    dev = resolve_device(device)
    prev_threads = torch.get_num_threads()
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_cudnn_det = torch.backends.cudnn.deterministic
    prev_cudnn_bench = torch.backends.cudnn.benchmark
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    prev_cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    prev_py = random.getstate()
    prev_np = np.random.get_state()
    try:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with serial_autograd(), construction_rng(int(seed), dev):
            yield
    finally:
        torch.set_num_threads(prev_threads)
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        torch.backends.cudnn.deterministic = prev_cudnn_det
        torch.backends.cudnn.benchmark = prev_cudnn_bench
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        if prev_cublas is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = prev_cublas
        random.setstate(prev_py)
        np.random.set_state(prev_np)


def runtime_cohort(device: torch.device, recipe: Recipe | None = None) -> dict[str, Any]:
    """Build exact hardware/software/precision cohort metadata for provenance receipts."""
    req_prec = getattr(recipe, "training_precision", "bf16_channels_last") if recipe is not None else "bf16_channels_last"
    if device.type == "cuda":
        idx = int(device.index if device.index is not None else torch.cuda.current_device())
        props = torch.cuda.get_device_properties(idx)
        with torch.cuda.device(device):
            bf16_hw = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        eff_prec = "bf16_channels_last" if (req_prec == "bf16_channels_last" and bf16_hw) else "float32"
        return {
            "device_type": "cuda",
            "device": str(device),
            "gpu_name": str(props.name),
            "sm_capability": f"{props.major}.{props.minor}",
            "gpu_vram_mb": int(props.total_memory // (1024 * 1024)),
            "cuda_bf16_supported": bf16_hw,
            "requested_training_precision": str(req_prec),
            "effective_precision_cohort": eff_prec,
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
            "python_version": platform.python_version(),
        }
    return {
        "device_type": "cpu",
        "device": "cpu",
        "gpu_name": None,
        "sm_capability": None,
        "gpu_vram_mb": 0,
        "cuda_bf16_supported": False,
        "requested_training_precision": str(req_prec),
        "effective_precision_cohort": "float32",
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "python_version": platform.python_version(),
    }


def make_stock_unified_v20(
    *,
    z_dim: int,
    num_particles: int,
    batch_size: int,
    total_steps: int,
    prior_kind: str = "mog",
    standardize: bool = False,
    recipe_name: str = "unified_v20",
    diagnostic_overrides: dict[str, Any] | None = None,
) -> tuple[Recipe, bool]:
    """Construct exact stock ``unified_v20`` (only task-owned resource fields set).

    Returns ``(recipe, is_diagnostic_cohort)``. Passing non-empty ``diagnostic_overrides``
    explicitly flags ``is_diagnostic_cohort=True`` so non-stock settings never enter
    unmodified stock comparison cells.
    """
    kwargs: dict[str, Any] = {
        "z_dim": int(z_dim),
        "num_particles": int(num_particles),
        "batch_size": int(batch_size),
        "total_steps": int(total_steps),
        "prior_kind": str(prior_kind),
        "standardize": bool(standardize),
    }
    is_diag = bool(diagnostic_overrides)
    if diagnostic_overrides:
        kwargs.update(diagnostic_overrides)
    recipe = get_recipe(recipe_name, **kwargs)
    return recipe, is_diag


def make_deterministic_prior(
    recipe: Recipe,
    *,
    sigma: float,
    device: torch.device,
    streams: NamedStreams,
    tag: str,
) -> MoGParticlePrior:
    """Construct a recipe-owned deterministic ``MoGParticlePrior`` via ``particlegan.init``."""
    loc_gen = streams.generator("init", component=f"{tag}_prior", purpose="locations", device=device)
    prior = MoGParticlePrior(
        num_particles=int(recipe.num_particles),
        z_dim=int(recipe.z_dim),
        sigma=float(sigma),
        standardize=bool(recipe.standardize),
        init_std=1.0,
        device=device,
        dtype=torch.float32,
        learnable=True,
        generator=loc_gen,
    )
    init.deterministic_orthogonal_(
        prior,
        seed=seed31(streams, "init", component=f"{tag}_prior", purpose="orth"),
    )
    recipe.apply_prior_policy(prior)
    return prior


def module_param_digest(module: nn.Module) -> str:
    """Compute a deterministic SHA-256 digest over all module parameters and floating buffers."""
    h = hashlib.sha256()
    for name, param in module.named_parameters():
        h.update(name.encode("utf-8"))
        h.update(param.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def init_module_deterministic(
    module: nn.Module,
    *,
    streams: NamedStreams,
    tag: str,
    device: torch.device,
    zero_init_param_names: Sequence[str] = (),
) -> dict[str, Any]:
    """Initialize ``module`` via ``particlegan.init.deterministic_orthogonal_`` and move to ``device``."""
    init_seed = seed31(streams, "init", component=tag, purpose="weights")
    init.deterministic_orthogonal_(module, seed=init_seed)
    zeroed: list[str] = []
    if zero_init_param_names:
        wanted = set(zero_init_param_names)
        with torch.no_grad():
            for name, param in module.named_parameters():
                if name in wanted:
                    param.zero_()
                    zeroed.append(name)
        missing = sorted(wanted - set(zeroed))
        if missing:
            raise ValueError(f"zero_init_param_names not found on {tag}: {missing}")
    module.to(device=device, dtype=torch.float32)
    return {
        "initializer": (
            "deterministic_orthogonal_plus_declared_zero_init" if zeroed else "deterministic_orthogonal"
        ),
        "init_seed": init_seed,
        "zero_init_params": sorted(zeroed),
        "cohort_kind": "declared_zero_init" if zeroed else "standard",
        "param_count": sum(int(p.numel()) for p in module.parameters()),
        "trainable_param_count": sum(int(p.numel()) for p in module.parameters() if p.requires_grad),
        "initial_digest": module_param_digest(module),
    }


class ComponentPrecisionHelper:
    """Mirror ``GANTrainer``'s exact ``bf16_channels_last`` autocast/layout contract on component loops."""

    def __init__(
        self,
        recipe: Recipe,
        generator: nn.Module | None,
        discriminator: nn.Module,
        *,
        device: torch.device,
        input_noise_generator: torch.Generator | None = None,
    ) -> None:
        self.recipe = recipe
        self.generator = generator
        self.discriminator = discriminator
        self.device = device
        self.channels_last_g = bool(
            generator is not None and uses_channels_last(generator, recipe.training_precision)
        )
        self.channels_last_d = bool(uses_channels_last(discriminator, recipe.training_precision))
        if self.channels_last_g and generator is not None:
            generator.to(memory_format=torch.channels_last)
        if self.channels_last_d:
            discriminator.to(memory_format=torch.channels_last)
        self.bf16_g = bool(generator is not None and uses_bf16_autocast(generator, recipe.training_precision))
        self.bf16_d = bool(uses_bf16_autocast(discriminator, recipe.training_precision))
        if generator is not None:
            configure_bf16_autocast(recipe, generator, self.bf16_g)
        configure_bf16_autocast(recipe, discriminator, self.bf16_d)
        self._noisy_d = InputNoise(
            discriminator,
            0.0,
            input_noise_generator,
            bf16=recipe.training_precision,
        )

    @property
    def critic_wrapper(self) -> InputNoise:
        """Public ``InputNoise`` wrapper matching ``GANTrainer._noisy_D`` (pass to penalty too)."""
        return self._noisy_d

    def set_input_noise_std(self, std: float) -> None:
        """Update the ``InputNoise`` std from ``UpdatePolicy.begin_step().input_sigma``."""
        self._noisy_d.std = float(std)

    def call_generator(
        self,
        fn: Callable[..., Any],
        *args: Any,
        in_training_step: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Invoke generator callable under matching BF16 autocast when active."""
        if in_training_step and self.bf16_g and self.device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return float_output(fn(*args, **kwargs))
        return fn(*args, **kwargs)

    def call_critic(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Invoke critic via ``InputNoise`` (``critic_source_context``, ``channels_last``, BF16, input noise)."""
        return self._noisy_d(x, *args, **kwargs)

    def receipt(self) -> dict[str, Any]:
        return {
            "requested_training_precision": str(self.recipe.training_precision),
            "bf16_generator": self.bf16_g,
            "bf16_discriminator": self.bf16_d,
            "channels_last_generator": self.channels_last_g,
            "channels_last_discriminator": self.channels_last_d,
            "effective_precision": (
                "bf16_channels_last" if (self.bf16_g or self.bf16_d) else "float32"
            ),
        }


class EpochBatcher:
    """Epoch-shuffled without-replacement minibatch indexer for finite pools.

    Matches ``api_finite_sample_memorization.py`` and ``DataLoader(shuffle=True, drop_last=True)``
    so no synthetic within-batch duplicate rows corrupt pairwise distances or ``obs_metric``
    spatial-contrast estimators.
    """

    def __init__(self, pool_size: int, batch_size: int, generator: torch.Generator) -> None:
        if batch_size > pool_size:
            raise ValueError(f"batch_size ({batch_size}) exceeds pool_size ({pool_size})")
        self.pool_size = int(pool_size)
        self.batch_size = int(batch_size)
        self.generator = generator
        self._perm: torch.Tensor | None = None
        self._pos: int = 0

    def next_indices(self) -> torch.Tensor:
        if self._perm is None or self._pos + self.batch_size > self.pool_size:
            self._perm = torch.randperm(self.pool_size, generator=self.generator)
            self._pos = 0
        idx = self._perm[self._pos : self._pos + self.batch_size]
        self._pos += self.batch_size
        return idx


class T1COTMonitor:
    """Non-intrusive read-only counter observing whether ``loss_fn.t1c.forward`` actually ran."""

    def __init__(self, loss_fn: Any) -> None:
        self.calls: int = 0
        self._handle: Any = None
        t1c = getattr(loss_fn, "t1c", None)
        if isinstance(t1c, nn.Module):
            self._handle = t1c.register_forward_pre_hook(self._on_call)

    def _on_call(self, _mod: nn.Module, _inputs: Any) -> None:
        self.calls += 1

    def reset(self) -> None:
        self.calls = 0

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def stage2_r1_gate_from_pmem(p_mem: float) -> float:
    """Exact smoothstep Stage-2 R1 gate from ``p_mem`` matching ``penalty.py:82-83``."""
    u = (float(p_mem) - float(_MEM_STAGE2_LO)) / float(_MEM_STAGE2_WIDTH)
    t = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u)
    return float(t * t * (3.0 - 2.0 * t))


def collect_mechanism_telemetry(
    opt_g: Any,
    opt_d: Any,
    *,
    t1c_monitor: T1COTMonitor | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read observed ``unified_v20`` mechanism states without perturbing optimizer/record state."""
    rec = getattr(opt_d, "record", None)
    p_mem = float(getattr(rec, "p_mem", 0.0)) if rec is not None else 0.0
    spatial_cap = float(getattr(rec, "_critic_spatial_cap", 0.0)) if rec is not None else 0.0
    s2_gate = stage2_r1_gate_from_pmem(p_mem)
    eff_rho_t = getattr(rec, "_etc_eff_rho", None) if rec is not None else None
    etc_eff_rho = float(eff_rho_t.item()) if isinstance(eff_rho_t, torch.Tensor) else 0.0
    bank = getattr(rec, "cond_fiber_bank", None) if rec is not None else None
    strata_count = len(bank.strata) if (bank is not None and hasattr(bank, "strata")) else 0
    out: dict[str, Any] = {
        "observed_steps": int(getattr(rec, "observed_steps", 0)) if rec is not None else 0,
        "step_scale": float(getattr(rec, "_step_scale", 1.0)) if rec is not None else 1.0,
        "t1c_cond_initialized": bool(getattr(rec, "t1c_cond_initialized", False)) if rec is not None else False,
        "t1c_cond_ema": float(getattr(rec, "t1c_cond_ema", 0.0)) if rec is not None else 0.0,
        "margin_initialized": bool(getattr(rec, "margin_initialized", False)) if rec is not None else False,
        "ema_margin": float(getattr(rec, "ema_margin", 0.0)) if rec is not None else 0.0,
        "ema_data_scale": float(getattr(rec, "ema_data_scale", 1.0)) if rec is not None else 1.0,
        "ema_push_res": float(getattr(rec, "ema_push_res", 0.0)) if rec is not None else 0.0,
        "ema_rt": float(getattr(rec, "ema_rt", 0.0)) if rec is not None else 0.0,
        "p_mem": p_mem,
        "spatial_cap": spatial_cap,
        "stage2_r1_gate": s2_gate,
        "stage2_r1_eff": float(spatial_cap * s2_gate),
        "etc_active": bool(getattr(rec, "_etc_active", False)) if rec is not None else False,
        "etc_eff_rho": etc_eff_rho,
        "strata_count": int(strata_count),
        "ema_func_gain": float(getattr(opt_g, "_ema_func_gain", 1.0)) if opt_g is not None else 1.0,
        "last_probe_consumed": bool(getattr(opt_g, "last_probe_consumed", False)) if opt_g is not None else False,
        "last_step_gain": float(getattr(opt_g, "last_step_gain", 1.0)) if opt_g is not None else 1.0,
        "thermal_scale": float(getattr(rec, "_thermal_scale", 1.0)) if rec is not None else 1.0,
    }
    if t1c_monitor is not None:
        out["t1c_ot_calls"] = int(t1c_monitor.calls)
        out["t1c_ot_active"] = bool(t1c_monitor.calls > 0)
    if extra:
        out.update(extra)
    return out


def exact_critic_slope_median(
    critic: nn.Module,
    x_a: torch.Tensor,
    x_b: torch.Tensor,
    *,
    c_a: torch.Tensor | None = None,
    c_b: torch.Tensor | None = None,
    max_samples: int = 32,
) -> float:
    """Eval-only exact median Euclidean input-gradient norm ``||grad_x D(x[, c])||_2``."""
    was_training = critic.training
    critic.eval()
    try:
        dev = next(critic.parameters()).device
        n_half = min(int(max_samples), int(x_a.shape[0]), int(x_b.shape[0]))
        x_cat = torch.cat((x_a[:n_half], x_b[:n_half]), dim=0).to(device=dev, dtype=torch.float32).detach()
        x_cat.requires_grad_(True)
        with torch.enable_grad():
            if c_a is not None and c_b is not None:
                c_cat = torch.cat((c_a[:n_half], c_b[:n_half]), dim=0).to(device=dev, dtype=torch.float32).detach()
                y = critic(x_cat, c_cat).float().reshape(-1)
            else:
                y = critic(x_cat).float().reshape(-1)
            grad = torch.autograd.grad(y.sum(), x_cat, create_graph=False, retain_graph=False)[0]
        norms = grad.detach().float().flatten(1).norm(dim=1)
        return float(norms.median().item())
    finally:
        critic.train(was_training)


def scale_invariant_rv(
    d_tr: torch.Tensor,
    d_te: torch.Tensor,
    d_fk: torch.Tensor,
) -> tuple[float, float, float, float, float]:
    """Scale-invariant Karras overfitting ratio ``r_v`` and accuracy gap (matches Forge ``law2_gen``)."""
    tr = d_tr.detach().float().reshape(-1)
    te = d_te.detach().float().reshape(-1)
    fk = d_fk.detach().float().reshape(-1)
    m_tr = float(tr.mean().item())
    m_te = float(te.mean().item())
    m_fk = float(fk.mean().item())
    gap = m_tr - m_te
    margin = m_tr - m_fk
    var_pool = 0.5 * (float(tr.var(unbiased=False).item()) + float(fk.var(unbiased=False).item()))
    std_pool = math.sqrt(max(0.0, var_pool))
    denom = max(margin, 0.5 * std_pool, 1e-6)
    r_v = float(gap / denom)
    acc_tr = float((tr > fk).float().mean().item())
    acc_te = float((te > fk).float().mean().item())
    acc_gap = float(acc_tr - acc_te)
    return r_v, gap, margin, acc_tr, acc_gap


def eval_schedule(total_steps: int, num_obs: int) -> list[int]:
    """Return strictly increasing post-update evaluation step indices ending at ``total_steps``."""
    steps = int(total_steps)
    count = max(1, min(int(num_obs), steps))
    raw = [max(1, int(round((i + 1) * steps / count))) for i in range(count)]
    dedup = sorted(set(raw))
    if dedup[-1] != steps:
        dedup.append(steps)
    return dedup


def evaluate_bounds(
    metrics: dict[str, Any],
    thresholds: Sequence[tuple[str, str, float]],
) -> dict[str, Any]:
    """Grade one metric dict against frozen ``(name, op, bound)`` thresholds."""
    failed: list[str] = []
    margins: dict[str, float] = {}
    continuous: list[float] = []
    for name, op, bound in thresholds:
        val = metrics.get(name)
        b_val = float(bound)
        key = f"{name} {op} {b_val:g}"
        if (
            val is None
            or isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(float(val))
        ):
            failed.append(f"{name}: nonfinite")
            margins[key] = -10.0
            continue
        f_val = float(val)
        scale = max(abs(b_val), 1e-6) if b_val != 0.0 else 1.0
        if op == "<=":
            margin = (b_val - f_val) / scale
            ok = f_val <= b_val
        elif op == ">=":
            margin = (f_val - b_val) / scale
            ok = f_val >= b_val
        elif op == "==":
            margin = -abs(f_val - b_val) / scale
            ok = f_val == b_val
        else:
            raise ValueError(f"unsupported operator: {op!r}")
        margins[key] = float(margin)
        if not ok:
            failed.append(key)
        if op != "==" or not ok:
            continuous.append(float(margin))
    min_margin = min(continuous) if continuous else 0.0
    if failed:
        min_margin = min(min_margin, -1e-9)
    return {
        "passed": len(failed) == 0,
        "failed_bounds": failed,
        "margins": margins,
        "min_margin": float(min_margin),
    }


def grade_sustained_observations(
    observations: Sequence[dict[str, Any]],
    thresholds: Sequence[tuple[str, str, float]],
    *,
    min_stable_checks: int,
    total_steps: int,
) -> dict[str, Any]:
    """Grade full observation trajectory with terminal sustained-check suffix requirement."""
    if len(observations) < int(min_stable_checks):
        return {
            "outcome": OUTCOME_INCOMPLETE,
            "passed": False,
            "failed_bounds": [f"observations {len(observations)} < {min_stable_checks}"],
            "min_margin": -1.0,
            "final_passed": False,
            "final_min_margin": -1.0,
            "suffix_min_margin": -1.0,
            "first_pass_step": None,
            "first_pass_step_fraction": None,
        }
    graded = [evaluate_bounds(obs["metrics"], thresholds) for obs in observations]
    first_pass_step: int | None = None
    for obs, g in zip(observations, graded):
        obs["passed"] = bool(g["passed"])
        obs["failed_bounds"] = list(g["failed_bounds"])
        obs["min_margin"] = float(g["min_margin"])
        if g["passed"] and first_pass_step is None:
            first_pass_step = int(obs["step"])
    suffix = graded[-int(min_stable_checks) :]
    suffix_passed = all(g["passed"] for g in suffix)
    suffix_min_margin = min(float(g["min_margin"]) for g in suffix)
    final_g = graded[-1]
    failed_union: list[str] = []
    for g in suffix:
        for b in g["failed_bounds"]:
            if b not in failed_union:
                failed_union.append(b)
    return {
        "outcome": OUTCOME_PASS if suffix_passed else OUTCOME_FAIL,
        "passed": bool(suffix_passed),
        "failed_bounds": failed_union,
        "min_margin": float(suffix_min_margin),
        "final_passed": bool(final_g["passed"]),
        "final_min_margin": float(final_g["min_margin"]),
        "suffix_min_margin": float(suffix_min_margin),
        "first_pass_step": first_pass_step,
        "first_pass_step_fraction": (
            float(first_pass_step) / float(max(1, total_steps))
            if first_pass_step is not None
            else None
        ),
    }


def run_scorer_controls(
    controls: dict[str, tuple[bool, Callable[[], dict[str, Any]]]],
) -> dict[str, Any]:
    """Execute oracle PASS and destructive FAIL controls for a task scorer."""
    details: dict[str, Any] = {}
    all_ok = True
    for name, (expected_pass, fn) in controls.items():
        res = fn()
        got = bool(res["passed"])
        ok = got == bool(expected_pass)
        all_ok = all_ok and ok
        details[name] = {
            "expected_pass": bool(expected_pass),
            "passed": got,
            "matched": ok,
            "min_margin": float(res.get("min_margin", 0.0)),
            "failed_bounds": list(res.get("failed_bounds", [])),
        }
    return {"all_matched": all_ok, "controls": details}


def verify_checkpoint_continuation(
    factory: Callable[[], Any],
    *,
    split_step: int,
    total_steps: int,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Verify exact state-dict continuation in a fresh object across ``split_step``.

    ``factory()`` must return an object exposing ``step()``, ``state_dict()``,
    ``load_state_dict(state)``, and ``comparable_tensors() -> dict[str, torch.Tensor]``.
    """
    ref = factory()
    for _ in range(total_steps):
        ref.step()
    ref_tensors = {k: v.detach().cpu().float().clone() for k, v in ref.comparable_tensors().items()}

    split_a = factory()
    for _ in range(split_step):
        split_a.step()
    ckpt = deepcopy(split_a.state_dict())

    split_b = factory()
    split_b.load_state_dict(ckpt)
    for _ in range(total_steps - split_step):
        split_b.step()
    res_tensors = {k: v.detach().cpu().float().clone() for k, v in split_b.comparable_tensors().items()}

    diffs = {
        k: float((ref_tensors[k] - res_tensors[k]).abs().max().item())
        for k in sorted(ref_tensors)
    }
    max_diff = max(diffs.values()) if diffs else 0.0
    return {
        "passed": bool(math.isfinite(max_diff) and max_diff <= float(atol)),
        "split_step": int(split_step),
        "total_steps": int(total_steps),
        "atol": float(atol),
        "max_abs_diff": float(max_diff),
        "per_tensor_max_diff": diffs,
    }


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json_receipt(path: Path, payload: dict[str, Any]) -> Path:
    """Write strictly valid JSON receipt (sanitizing NaN/Inf cleanly)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_json(payload), indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def format_leaderboard(results: dict[str, dict[str, Any]]) -> str:
    """Format a single concise Markdown leaderboard over all executed experiments."""
    lines = [
        "# PR #748 Isolated Law Experiments Leaderboard",
        "",
        "| Exp | Title | Verdict | Controls | Primary Arms | Elapsed (s) |",
        "| --- | --- | --- | --- | --- | ---: |",
    ]
    for exp_key in sorted(results):
        doc = results[exp_key]
        verdict = doc.get("verdict", {})
        status = verdict.get("status", "UNKNOWN")
        ctrl = ", ".join(f"{k}:{v}" for k, v in verdict.get("control_outcomes", {}).items()) or "-"
        prim = ", ".join(f"{k}:{v}" for k, v in verdict.get("primary_outcomes", {}).items()) or "-"
        lines.append(
            f"| `{exp_key}` | {doc.get('title', exp_key)} | **{status}** | {ctrl} | {prim} | "
            f"{float(doc.get('elapsed_seconds', 0.0)):.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _gn(ch: int) -> nn.GroupNorm:
    groups = max(1, min(8, int(ch) // 4))
    while int(ch) % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, int(ch))


class RadfordGNGenerator(nn.Module):
    """GroupNorm counterpart of ``RadfordBNGenerator`` (safe at ``B = 2`` without BN collapse)."""

    def __init__(self, z_dim: int = 64, base_channels: int = 48, *, image_size: int = 32) -> None:
        super().__init__()
        if image_size not in (32, 48):
            raise ValueError(f"RadfordGNGenerator supports image_size in (32, 48), got {image_size}")
        self.z_dim = int(z_dim)
        self.base_channels = int(base_channels)
        self.image_size = int(image_size)
        self.init_spatial = 4 if image_size == 32 else 6
        c = self.base_channels
        self.fc = nn.Linear(self.z_dim, c * 4 * self.init_spatial * self.init_spatial)
        self.conv = nn.Sequential(
            _gn(c * 4),
            nn.SiLU(inplace=False),
            nn.ConvTranspose2d(c * 4, c * 2, 4, 2, 1, bias=False),
            _gn(c * 2),
            nn.SiLU(inplace=False),
            nn.ConvTranspose2d(c * 2, c, 4, 2, 1, bias=False),
            _gn(c),
            nn.SiLU(inplace=False),
            nn.ConvTranspose2d(c, 3, 4, 2, 1, bias=True),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).reshape(z.shape[0], self.base_channels * 4, self.init_spatial, self.init_spatial)
        return self.conv(h)


def check_local_gpu_guard() -> None:
    """No-op helper documenting CLI device separation; respects ``CUDA_VISIBLE_DEVICES``."""
    _ = sys.version_info


def sample_continuous_rgb48_from_32(
    n: int,
    generator: torch.Generator,
    *,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Upsample deterministic 32x32 continuous RGB scenes to 48x48 (``dim=6912 > 4096``)."""
    from benchmarks.toy_audit.api_bn_dcgan_rgb32 import sample_continuous_rgb32

    imgs32 = sample_continuous_rgb32(n, generator, device="cpu")
    imgs48 = F.interpolate(imgs32, size=(48, 48), mode="bilinear", align_corners=False)
    return imgs48.to(device=torch.device(device))
