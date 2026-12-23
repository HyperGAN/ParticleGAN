"""SGDA, normalized steps and spectral dual-norm steps for fixed GAN recipes.

Learning rates are step sizes in each algorithm's own units. G and E belong
to one player for global normalization; the learned prior is a separate
player. The graft uses the norm of Adam's *unit-learning-rate* direction,
so the scheduled learning rate is applied exactly once.
"""
from copy import deepcopy
from dataclasses import asdict
import math

import torch
from torch.optim import Optimizer

from ..grad_regularizers import CriticStepRecord
from .convolution_frobenius import frobenius_direction
from .gram_polar import GRAM_DENSE_PROFILE, guarded_gram_polar
from .gram_svd_fallback import VERSION as FALLBACK_DENSE_PROFILE, Counters, svd_fallback_polar

CPU_POLAR_DENSE_PROFILE = "polar_cpu_v1"
_BATCHED_GRAM_MIN_DIM = 256


NORMALIZED_FAMILIES = (
    "sgda", "nsgda_global", "nsgda_layer", "ada_nsgda", "dualnorm",
    "dualnorm_D_only", "particle_rownorm_only", "t4_equil", "unified_equil",
    "unified_v11_equil", "unified_v12_equil", "unified_v14_equil", "unified_v15_equil", "unified_v16_equil", "unified_v17_equil", "unified_v18_equil", "unified_v19_equil", "unified_v20_equil", "unified_v21_equil", "unified_v22_equil",
    "axiom", "axiom_v7", "wfr_core", "r4_mp_no_ns", "r4_no_secant_band",
    "law4_energy_v1", "law4_energy_v2", "law4_energy_v3", "law4_energy_v4", "law4_energy_v5", "law4_energy_v6",
    "law4_energy_v7", "law4_energy_v8", "law4_energy_v9", "law4_energy_v10", "law4_energy_v11",
)
_ROLES = {"generator", "encoder", "router", "noise", "critic", "prior", "table"}
_CONVOLUTION_VERSION = "per_offset_polar_v1"
_FROBENIUS_CONVOLUTION_VERSION = "per_offset_frobenius_hybrid_v1"
_QUINTIC_CONVOLUTION_VERSION = "per_offset_quintic_hybrid_v1"
_NEWTON_SCHULZ_VERSION = 3
_BATCHED_SVD_VERSION = 1
NEWTON_SCHULZ_DENSE_PROFILE = "newton_schulz_v1"
NEWTON_SCHULZ_HYBRID_DENSE_PROFILE = "newton_schulz_hybrid_v1"
_NEWTON_SCHULZ_DENSE_PROFILES = (NEWTON_SCHULZ_DENSE_PROFILE, NEWTON_SCHULZ_HYBRID_DENSE_PROFILE)


def _convolution_version(rule):
    if rule == "frobenius":
        return _FROBENIUS_CONVOLUTION_VERSION
    if rule == "quintic":
        return _QUINTIC_CONVOLUTION_VERSION
    return _CONVOLUTION_VERSION


def convolution_parameter_groups(groups, modules, *, family, convolution_rule="polar"):
    """Bind kernel updates to module semantics, never infer layout from shape.

    Only DualNorm kernel groups are split. Groups without eligible kernels
    retain their original parameters and fields, including checkpoint layout.
    A bare parameter iterable has no module contract and cannot use this hook.
    """
    if convolution_rule not in ("polar", "frobenius", "quintic"):
        raise ValueError("optimizer convolution rule must be polar, frobenius or quintic")
    if family not in ("dualnorm", "dualnorm_D_only"):
        return groups
    kernels = {}
    for root in modules:
        if root is None:
            continue
        for module in root.modules():
            if not isinstance(module, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                continue
            metadata = {
                "update_version": _convolution_version(convolution_rule),
                "layout": ("conv_transpose2d_in_out" if isinstance(module, torch.nn.ConvTranspose2d)
                           else "conv2d_out_in"),
                "groups": module.groups, "in_channels": module.in_channels,
                "out_channels": module.out_channels, "kernel_size": list(module.kernel_size),
            }
            identifier = id(module.weight)
            if identifier in kernels and kernels[identifier] != metadata:
                raise ValueError("shared convolution weight has incompatible module layouts")
            kernels[identifier] = metadata
    result = []
    for original in groups:
        role = original.get("role", original.get("forge_role", "generator"))
        eligible = role not in ("prior", "table") and (family == "dualnorm" or role == "critic")
        parameters = list(original["params"])
        if not eligible or not any(id(p) in kernels for p in parameters):
            result.append({**original, "params": parameters})
            continue
        if "dualnorm_convolution" in original:
            raise ValueError("module convolution metadata cannot replace explicit group metadata")
        pending = []
        for parameter in parameters:
            metadata = kernels.get(id(parameter))
            if metadata is None:
                pending.append(parameter)
                continue
            if pending:
                result.append({**original, "params": pending})
                pending = []
            result.append({**original, "params": [parameter],
                           "dualnorm_convolution": deepcopy(metadata)})
        if pending:
            result.append({**original, "params": pending})
    return result


def _validate_convolution_group(group, convolution_rule="polar"):
    metadata = group["dualnorm_convolution"]
    fields = {"update_version", "layout", "groups", "in_channels", "out_channels", "kernel_size"}
    if (group["algorithm"] != "dualnorm" or len(group["params"]) != 1
            or not isinstance(metadata, dict) or set(metadata) != fields
            or metadata["update_version"] != _convolution_version(convolution_rule)
            or metadata["layout"] not in ("conv2d_out_in", "conv_transpose2d_in_out")):
        raise ValueError("invalid DualNorm convolution group or update version")
    for key in ("groups", "in_channels", "out_channels"):
        if type(metadata[key]) is not int or metadata[key] <= 0:
            raise ValueError("invalid DualNorm convolution channels or groups")
    groups, inputs, outputs = (metadata[key] for key in ("groups", "in_channels", "out_channels"))
    kernel = metadata["kernel_size"]
    if (inputs % groups or outputs % groups or not isinstance(kernel, list) or len(kernel) != 2
            or any(type(size) is not int or size <= 0 for size in kernel)):
        raise ValueError("invalid DualNorm convolution kernel or channel groups")
    channels = ((outputs, inputs // groups) if metadata["layout"] == "conv2d_out_in"
                else (inputs, outputs // groups))
    parameter = group["params"][0]
    if not parameter.is_floating_point() or tuple(parameter.shape) != (*channels, *kernel):
        raise ValueError("DualNorm convolution metadata differs from the kernel shape")


def _convolution_matrices(tensor, metadata):
    """Yield writable [output/group, input/group] views in storage order."""
    transposed = metadata["layout"] == "conv_transpose2d_in_out"
    channels = metadata["in_channels"] if transposed else metadata["out_channels"]
    per_group = channels // metadata["groups"]
    for group in range(metadata["groups"]):
        for row in range(metadata["kernel_size"][0]):
            for column in range(metadata["kernel_size"][1]):
                matrix = tensor[group * per_group:(group + 1) * per_group, :, row, column]
                yield matrix.T if transposed else matrix


def _convolution_batch(tensor, metadata):
    """Return channel matrices in [group, row, column] order."""
    groups = metadata["groups"]
    inputs = metadata["in_channels"] // groups
    outputs = metadata["out_channels"] // groups
    kernel = metadata["kernel_size"]
    transposed = metadata["layout"] == "conv_transpose2d_in_out"
    channels = (inputs, outputs) if transposed else (outputs, inputs)
    storage = tensor.reshape(groups, *channels, *kernel)
    return storage.permute(0, 3, 4, 2, 1) if transposed else storage.permute(0, 3, 4, 1, 2)


def _polar_initial(oriented, smoothing):
    width = oriented.shape[-1]
    identity = torch.eye(width, device=oriented.device, dtype=oriented.dtype)
    normalizer = oriented.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(smoothing)
    scaled = oriented / normalizer
    regularizer = smoothing / normalizer
    trace = scaled.square().sum(dim=(-2, -1), keepdim=True) + width * regularizer.square()
    result = scaled / trace.sqrt()
    lower = regularizer * identity / trace.sqrt()
    return scaled, regularizer, result, lower, identity


def _polar_block(result, lower, identity):
    for _ in range(4):
        correction = .5 * (3 * identity - result.mT @ result - lower.mT @ lower)
        result = result @ correction
        lower = lower @ correction
    return result, lower


def _polar_failed(result, lower, scaled, regularizer, identity):
    residual = (identity - result.mT @ result - lower.mT @ lower).abs().sum(-1).amax(-1)
    # Orthogonality alone is insufficient: shared right updates also preserve
    # smoothing * result == M * lower. Check that original-input relation.
    denominator = regularizer.flatten() * result.norm(dim=(-2, -1))
    relation = ((regularizer * result - scaled @ lower).norm(dim=(-2, -1))
                / denominator.clamp_min(torch.finfo(result.dtype).tiny))
    return (~torch.isfinite(result).all(dim=(-2, -1)) | ~torch.isfinite(residual)
            | (residual > 1e-3) | ~torch.isfinite(relation) | (relation > 1e-3))


class _PolarGraphs:
    """Pure tensor blocks; no parameter, optimizer state or RNG is captured."""

    def __init__(self, oriented, smoothing, *, stream, pool):
        self.scaled, self.regularizer, self.result, self.lower, self.identity = [
            value.clone() for value in _polar_initial(oriented, smoothing)]
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # Establish cuBLAS workspaces outside capture on the shared stream.
            for _ in range(3):
                _polar_block(self.result, self.lower, self.identity)
                _polar_failed(self.result, self.lower, self.scaled, self.regularizer, self.identity)
        torch.cuda.current_stream().wait_stream(stream)
        self.block = torch.cuda.CUDAGraph()
        self.guard = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.block, stream=stream, pool=pool):
            result, lower = _polar_block(self.result, self.lower, self.identity)
            self.result.copy_(result)
            self.lower.copy_(lower)
        with torch.cuda.graph(self.guard, stream=stream, pool=pool):
            self.failed = _polar_failed(self.result, self.lower, self.scaled,
                                        self.regularizer, self.identity)
        torch.cuda.current_stream().wait_stream(stream)

    def solve(self, oriented, smoothing):
        initial = _polar_initial(oriented, smoothing)
        for target, source in zip((self.scaled, self.regularizer, self.result, self.lower), initial):
            target.copy_(source)
        for iteration in range(4, 33, 4):
            self.block.replay()
            if iteration >= 8:
                self.guard.replay()
                if not bool(self.failed.any()):
                    break
        return self.result, self.failed


class _PolarGraphCache:
    """Optimizer-local graph ownership, including one workspace stream/device.

    Live entries retain their shared pool. Recreating a pool handle after all
    graphs have been freed is required by the CUDA allocator; this entire cache
    is discarded on checkpoint restore/deepcopy rather than partially evicted.
    """

    def __init__(self):
        self.entries, self.resources = {}, {}

    def solve(self, oriented, smoothing):
        key = (oriented.device, oriented.dtype, tuple(oriented.shape), smoothing,
               torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision(),
               torch.are_deterministic_algorithms_enabled(),
               torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
        with torch.cuda.device(oriented.device):
            if key not in self.entries:
                if oriented.device not in self.resources:
                    self.resources[oriented.device] = (torch.cuda.Stream(device=oriented.device),
                                                       torch.cuda.graph_pool_handle())
                stream, pool = self.resources[oriented.device]
                self.entries[key] = _PolarGraphs(oriented, smoothing, stream=stream, pool=pool)
            return self.entries[key].solve(oriented, smoothing)


def _newton_schulz_polar(matrices, *, smoothing, cache=None):
    """Batched regularized polar approximation, bounded at 32 cubic iterations.

    Orthogonalize [M; smoothing I] using the smaller channel Gram coordinates.
    Check orthogonality and the original-input relation every four iterations
    starting at eight; each residual limit is 1e-3. Failed matrices fall back
    individually to native SVD. Optimizer-owned CUDA graphs replay the same
    four-iteration tensor block and guards without recording model state or RNG.

    This explicitly different numerical rule retains absolute smoothing but
    has iteration/rounding error and omits native SVD's hard rank cutoff on its
    successful branch. For ill-conditioned directions that cutoff difference
    can be material; quality qualification is separate from solver convergence.
    """
    original_shape, original_dtype = matrices.shape, matrices.dtype
    if 0 in original_shape[-2:]:
        return torch.zeros_like(matrices)
    value = matrices.reshape(-1, *original_shape[-2:])
    if original_dtype not in (torch.float32, torch.float64):
        value = value.float()
    oriented = value.mT if value.shape[-2] < value.shape[-1] else value
    oriented = oriented.contiguous()
    if cache is not None:
        result, failed = cache.solve(oriented, smoothing)
    else:
        scaled, regularizer, result, lower, identity = _polar_initial(oriented, smoothing)
        for iteration in range(4, 33, 4):
            result, lower = _polar_block(result, lower, identity)
            if iteration >= 8:
                failed = _polar_failed(result, lower, scaled, regularizer, identity)
                if not bool(failed.any()):
                    break
    # Host decisions are made per kernel batch rather than per spatial offset.
    # Every rejected slice retains the original exact SVD update.
    for index in failed.nonzero(as_tuple=False).flatten().tolist():
        result[index] = polar_factor(oriented[index], smoothing=smoothing)
    if value.shape[-2] < value.shape[-1]:
        result = result.mT
    return result.reshape(original_shape).to(dtype=original_dtype)


def polar_factor(matrix, *, smoothing=0., backend="native"):
    """Return the polar direction with optional fixed-scale spectral smoothing.

    tau = max(rows, columns) * eps * s_max uses the SVD computation dtype.
    With smoothing > 0, singular weights are s / hypot(s, smoothing).
    Otherwise retained weights are one. Weights at or below tau stay zero.
    Float16/bfloat16 inputs retain the existing float32 computation policy;
    float32/float64 inputs are not cast. Exact SVD at every size makes the
    cutoff independent of an iterative polar approximation. No RNG is used.
    The opt-in CPU backend computes the entire polar operation on CPU, then
    returns to the input device/dtype. Accelerator rounding can differ; this
    is a declared numerical trainer change rather than a parity optimization.
    """
    if type(smoothing) not in (int, float) or not math.isfinite(smoothing) or smoothing < 0:
        raise ValueError("polar smoothing must be finite and nonnegative")
    if matrix.ndim != 2 or not matrix.is_floating_point():
        raise ValueError("polar_factor requires a floating-point matrix")
    if backend not in ("native", "cpu"):
        raise ValueError("polar backend must be native or cpu")
    if backend == "cpu" and matrix.device.type != "cpu":
        return polar_factor(matrix.cpu(), smoothing=smoothing).to(matrix)
    original_dtype = matrix.dtype
    value = matrix if original_dtype in (torch.float32, torch.float64) else matrix.float()
    if 0 in value.shape:
        return torch.zeros_like(matrix)
    left, singular, right = torch.linalg.svd(value, full_matrices=False)
    threshold = max(value.shape) * torch.finfo(value.dtype).eps * singular[0]
    if smoothing:
        weights = singular / torch.hypot(singular, torch.full_like(singular, smoothing))
        weights = weights * (singular > threshold)
        return ((left * weights) @ right).to(dtype=original_dtype)
    return ((left * (singular > threshold)) @ right).to(dtype=original_dtype)


def _batched_polar(matrices, *, smoothing):
    """Native smoothed SVD law in a single batch of small channel matrices.

    CUDA may choose a different SVD kernel for batched inputs. This is an
    explicit backend, with the same per-matrix rank cutoff and absolute
    smoothing, rather than a bitwise equivalence promise.
    """
    dtype = matrices.dtype
    value = matrices if dtype in (torch.float32, torch.float64) else matrices.float()
    left, singular, right = torch.linalg.svd(value, full_matrices=False)
    threshold = max(value.shape[-2:]) * torch.finfo(value.dtype).eps * singular[..., :1]
    weights = singular > threshold
    if smoothing:
        weights = weights * (singular / torch.hypot(singular, torch.full_like(singular, smoothing)))
    return ((left * weights.unsqueeze(-2)) @ right).to(dtype=dtype)


def _batched_cuda_gram_polar(matrices, *, smoothing):
    """Batched FP64 Gram polar map for large CUDA FP32 dense matrices with Weyl guard.

    Computes the exact same smoothed polar formula as ``polar_factor`` using
    scale-normalized FP64 Gram eigendecomposition in a single batched cuSOLVER
    launch, preserving the original FP32 rank cutoff
    ``tau = max(rows, cols) * eps_fp32 * s_max`` and absolute ``smoothing``.
    Returns ``(output, ok)`` where any slice failing finiteness, negative
    eigenvalue, or Weyl rank-cutoff separation bounds has ``ok[i] == False``
    so the caller falls back to exact per-matrix ``polar_factor``.
    """
    transposed = matrices.shape[-2] < matrices.shape[-1]
    work = matrices.mT if transposed else matrices
    rows, cols = work.shape[-2], work.shape[-1]
    input_finite = torch.isfinite(work).all(dim=(-2, -1))
    safe_work = torch.where(input_finite[:, None, None], work, 0.)
    value = safe_work.double()
    scale = value.abs().amax(dim=(-2, -1), keepdim=True)
    safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    z = value / safe_scale
    gram = z.mT @ z
    try:
        eigen, vectors = torch.linalg.eigh(gram, UPLO="L")
    except torch.linalg.LinAlgError:
        return None, torch.zeros(matrices.shape[0], dtype=torch.bool, device=matrices.device)
    unit = torch.finfo(torch.float64).eps / 2.
    # |||Z|^T |Z|||_F <= ||Z||_F^2 = tr(Z^T Z); ||G||_F = ||eigen||_2.
    z_frob_sq = gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).clamp_min(0.)
    gram_norm = eigen.norm(dim=-1, keepdim=True)
    gram_round = (rows * unit / (1. - rows * unit) + 2. * unit + unit * unit) * z_frob_sq
    diag_round = (cols * unit / (1. - cols * unit)) * gram_norm
    error = 8. * (gram_round + diag_round)
    constant = max(rows, cols) * torch.finfo(torch.float32).eps
    const_sq = constant * constant
    largest = eigen[..., -1:].clamp_min(0.)
    safe_keep = (eigen - error) > const_sq * (largest + error)
    safe_drop = (eigen + error) <= const_sq * (largest - error).clamp_min(0.)
    ok = (
        input_finite
        & torch.isfinite(eigen).all(dim=-1)
        & torch.isfinite(vectors).all(dim=(-2, -1))
        & torch.isfinite(error).all(dim=-1)
        & (eigen[..., 0] >= -error.squeeze(-1))
        & (safe_keep | safe_drop).all(dim=-1)
    )
    keep = eigen > const_sq * largest
    singular = eigen.clamp_min(0.).sqrt()
    if smoothing:
        scaled_lambda = safe_scale.new_tensor(smoothing) / safe_scale.squeeze(-1)
        lambda_finite = torch.isfinite(scaled_lambda).all(dim=-1)
        ok = ok & lambda_finite
        safe_lambda = torch.where(torch.isfinite(scaled_lambda), scaled_lambda, 1.)
        inverse = torch.where(keep, torch.hypot(singular, safe_lambda).reciprocal(),
                              torch.zeros_like(eigen))
    else:
        inverse = torch.where(keep, singular.clamp_min(torch.finfo(torch.float64).tiny).reciprocal(),
                              torch.zeros_like(eigen))
    direction64 = ((z @ vectors) * inverse.unsqueeze(-2)) @ vectors.mT
    output = direction64.to(dtype=torch.float32)
    ok = ok & torch.isfinite(direction64).all(dim=(-2, -1)) & torch.isfinite(output).all(dim=(-2, -1))
    if transposed:
        output = output.mT.contiguous()
    return output, ok


def _solve_batched_svd(optimizer, direction_batch):
    return _batched_polar(direction_batch, smoothing=optimizer.smoothing)


def _solve_frobenius(optimizer, direction_batch):
    return frobenius_direction(direction_batch, smoothing=optimizer.smoothing)


def _solve_quintic(optimizer, direction_batch):
    from .convolution_quintic import quintic_direction
    return quintic_direction(direction_batch, smoothing=optimizer.smoothing)


def _solve_quintic_graph(optimizer, direction_batch):
    from .convolution_quintic import QuinticGraphCache
    if getattr(optimizer, "_quintic_graphs", None) is None:
        optimizer._quintic_graphs = QuinticGraphCache()
    return optimizer._quintic_graphs.direction(direction_batch, smoothing=optimizer.smoothing)


def _solve_newton_schulz(optimizer, direction_batch):
    if getattr(optimizer, "_newton_graphs", None) is None:
        optimizer._newton_graphs = _PolarGraphCache()
    return _newton_schulz_polar(direction_batch, smoothing=optimizer.smoothing,
                                cache=optimizer._newton_graphs)


# Batched per-offset kernel solvers, keyed by NormalizedOptimizer._conv_batch_solver.
# Each maps a [group, row, column, out, in] direction batch to its update batch;
# graph caches are optimizer-owned, created lazily and never checkpointed.
_CONV_BATCH_SOLVERS = {
    "batched_svd": _solve_batched_svd,
    "frobenius": _solve_frobenius,
    "quintic": _solve_quintic,
    "quintic_graph": _solve_quintic_graph,
    "newton_schulz": _solve_newton_schulz,
}


class NormalizedOptimizer(Optimizer):
    """Role-aware optimizer, with native Adam only in the isolation arms.

    Groups use ``role='generator'|'encoder'|'critic'|'prior'``. A prior table
    must be alone in its group. For row-normalized prior updates, call
    ``set_sampled_rows(table, indices)`` with the actual generator-side draws
    before ``step``. Unsampled rows stay fixed even when standardization or
    a regularizer creates dense gradients. Multiple calls union sampled rows.
    A deliberately direct table group can set ``sampled_rows_required=False``:
    every direct row participates rather than being sampled. Recipe's ordinary
    ``direct_particles`` fixture instead belongs to the generator player.
    """

    def __init__(self, params, *, family="dualnorm", lr=.01, betas=(0., .999),
                 eps=1e-8, momentum=0., amsgrad=False, smoothing=0., convolution="none",
                 svd_backend="native", convolution_rule="polar", dense_profile="default", **options):
        if family not in NORMALIZED_FAMILIES:
            raise ValueError("unknown normalized optimizer family")
        if isinstance(momentum, bool) or momentum not in (0., .5, .9):
            raise ValueError("optimizer momentum must be 0, 0.5 or 0.9")
        if momentum != 0 and family not in ("dualnorm", "dualnorm_D_only"):
            raise ValueError("momentum is supported only by dualnorm arms")
        if type(smoothing) not in (int, float) or not math.isfinite(smoothing) or smoothing < 0:
            raise ValueError("optimizer smoothing must be finite and nonnegative")
        if smoothing and family != "dualnorm":
            raise ValueError("optimizer smoothing requires the dualnorm family")
        if convolution not in ("none", "per_offset"):
            raise ValueError("optimizer convolution must be none or per_offset")
        if convolution != "none" and family != "dualnorm":
            raise ValueError("optimizer convolution requires the dualnorm family")
        if svd_backend not in ("native", "cpu", "newton_schulz", "batched"):
            raise ValueError("optimizer SVD backend must be native, cpu, newton_schulz or batched")
        if svd_backend != "native" and family != "dualnorm":
            raise ValueError("optimizer SVD backend requires the dualnorm family")
        if svd_backend == "newton_schulz" and (convolution != "per_offset" or not smoothing):
            raise ValueError("newton_schulz requires per_offset convolution and positive smoothing")
        if svd_backend == "batched" and convolution != "per_offset":
            raise ValueError("batched SVD requires per_offset convolution")
        if type(dense_profile) is not str or dense_profile not in (
                "default", GRAM_DENSE_PROFILE, FALLBACK_DENSE_PROFILE,
                CPU_POLAR_DENSE_PROFILE, *_NEWTON_SCHULZ_DENSE_PROFILES):
            raise ValueError("unknown optimizer dense_profile")
        if dense_profile in (GRAM_DENSE_PROFILE, FALLBACK_DENSE_PROFILE, CPU_POLAR_DENSE_PROFILE) and (
                family != "dualnorm" or momentum != 0
                or (dense_profile != CPU_POLAR_DENSE_PROFILE and smoothing != .001)
                or svd_backend not in ("native", "batched")):
            raise ValueError("dense_profile requires zero-momentum full DualNorm, smoothing .001 "
                             "and native or batched SVD backend")
        if dense_profile in _NEWTON_SCHULZ_DENSE_PROFILES and (family != "dualnorm" or smoothing <= 0):
            raise ValueError("Newton-Schulz dense_profile requires full DualNorm and positive smoothing")
        if convolution_rule not in ("polar", "frobenius", "quintic"):
            raise ValueError("optimizer convolution rule must be polar, frobenius or quintic")
        if convolution_rule != "polar" and (
                family != "dualnorm" or convolution != "per_offset" or svd_backend not in ("native", "batched")):
            raise ValueError("nonpolar rules require full dualnorm, per_offset convolution and native or batched SVD backend")
        if isinstance(lr, bool) or not math.isfinite(lr) or lr < 0:
            raise ValueError("optimizer step size must be finite and nonnegative")
        if isinstance(eps, bool) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("optimizer epsilon must be finite and positive")
        betas = tuple(float(b) for b in betas)
        if len(betas) != 2 or any(not 0 <= b < 1 for b in betas):
            raise ValueError("betas must contain two values in [0, 1)")
        for key, value in options.items():
            if key not in {"weight_decay", "maximize", "differentiable", "capturable", "foreach", "fused"}:
                raise TypeError(f"unsupported normalized optimizer option: {key}")
            if value not in (None, False, 0):
                raise ValueError(f"normalized optimizers require disabled {key}")
        self.family, self.momentum = family, float(momentum)
        self.smoothing = float(smoothing)
        self.convolution = convolution
        self.convolution_rule = convolution_rule
        self.svd_backend = svd_backend
        self.dense_profile = dense_profile
        self._dense_profile_leaf_counters = {}
        self.recipe_optimizer_family = family
        self._sampled_rows = {}
        defaults = {"lr": float(lr), "betas": betas, "eps": float(eps), "amsgrad": bool(amsgrad),
                    "role": "generator", "weight_decay": 0., "maximize": False,
                    "differentiable": False, "capturable": False, "foreach": None,
                    "fused": None, **options}
        super().__init__(params, defaults)
        for group in self.param_groups:
            self._configure_group(group)
        self._validate_dense_profile_parameters()
        self._adam = None
        adam_groups = [group for group in self.param_groups if group["algorithm"] == "adam"]
        if adam_groups:
            self._adam = torch.optim.Adam(adam_groups, lr=lr, betas=betas, eps=eps,
                                          amsgrad=amsgrad, **options)
            self._refresh_adam()
        self.latent_damping = self.latent_history = None
        self.direct_response = self.direct_history = None

    def _validate_dense_profile_parameters(self):
        if self.dense_profile == "default":
            return
        for group in self.param_groups:
            if group["algorithm"] != "dualnorm" or "dualnorm_convolution" in group:
                continue
            for parameter in group["params"]:
                if parameter.ndim != 2:
                    continue
                if self.dense_profile in _NEWTON_SCHULZ_DENSE_PROFILES:
                    if (not parameter.is_floating_point()
                            or parameter.device.type not in ("cpu", "cuda")
                            or parameter.layout != torch.strided):
                        raise ValueError("Newton-Schulz dense_profile requires strided floating-point CPU/CUDA parameters")
                elif (parameter.dtype != torch.float32
                        or parameter.device.type not in ("cpu", "cuda")
                        or parameter.layout != torch.strided):
                    raise ValueError("dense_profile requires ordinary dense FP32 CPU/CUDA parameters")

    def _configure_group(self, group):
        role = group["role"]
        if role not in _ROLES:
            raise ValueError(f"unsupported optimizer role: {role}")
        if isinstance(group["lr"], bool) or not math.isfinite(group["lr"]) or group["lr"] < 0:
            raise ValueError("optimizer group step size must be finite and nonnegative")
        if isinstance(group["eps"], bool) or not math.isfinite(group["eps"]) or group["eps"] <= 0:
            raise ValueError("optimizer group epsilon must be finite and positive")
        group["betas"] = tuple(float(beta) for beta in group["betas"])
        if len(group["betas"]) != 2 or any(not 0 <= beta < 1 for beta in group["betas"]):
            raise ValueError("optimizer group betas must contain two values in [0, 1)")
        for key in ("weight_decay", "maximize", "differentiable", "capturable", "foreach", "fused"):
            if group[key] not in (None, False, 0):
                raise ValueError(f"normalized optimizer groups require disabled {key}")
        if self.family == "dualnorm_D_only":
            algorithm = "dualnorm" if role == "critic" else "adam"
        elif self.family == "particle_rownorm_only":
            algorithm = "rownorm" if role in ("prior", "table") else "adam"
        else:
            algorithm = self.family
        if algorithm == "dualnorm" and role in ("prior", "table"):
            algorithm = "rownorm"
        group["algorithm"] = algorithm
        if algorithm == "rownorm":
            if len(group["params"]) != 1 or group["params"][0].ndim != 2:
                raise ValueError("the prior table requires its own two-dimensional parameter group")
            group.setdefault("sampled_rows_required", True)
        if algorithm == "ada_nsgda" and group["betas"][0] != 0:
            raise ValueError("ada_nsgda requires beta1=0 in every group")
        if "dualnorm_convolution" in group:
            if self.convolution != "per_offset":
                raise ValueError("DualNorm convolution metadata requires convolution='per_offset'")
            _validate_convolution_group(group, self.convolution_rule)
        elif algorithm == "dualnorm" and any(p.ndim > 2 for p in group["params"]):
            raise ValueError("dualnorm high-rank weights require explicit Conv2d/ConvTranspose2d module metadata")

    def _refresh_adam(self):
        adam_groups = [g for g in self.param_groups if g["algorithm"] == "adam"]
        if adam_groups and self._adam is None:
            # An isolation arm may start with only a row-normalized table and
            # acquire trainable network/noise parameters later. Construct its
            # native component on first use, without introducing Adam into a
            # family whose groups all follow normalized rules.
            keys = ("lr", "betas", "eps", "amsgrad", "weight_decay", "maximize",
                    "differentiable", "capturable", "foreach", "fused")
            self._adam = torch.optim.Adam(adam_groups, **{key: self.defaults[key] for key in keys})
        if self._adam is not None:
            self._adam.param_groups = adam_groups
            self._adam.state = self.state

    def add_param_group(self, param_group):
        super().add_param_group(param_group)
        self._configure_group(self.param_groups[-1])
        if hasattr(self, "_adam"):
            self._refresh_adam()

    def __getstate__(self):
        # Optimizer's default pickle omits the role family, observer and native
        # Adam component; public checkpoint preflight also deep-copies us.
        return {key: value for key, value in self.__dict__.items()
                if key not in ("_newton_graphs", "_quintic_graphs",
                               "_dense_profile_leaf_counters", "_smoothing_scalars")}

    @property
    def dense_profile_stats(self):
        """Detached runtime snapshot; not checkpoint identity/state.

        Keys identify zero-based group:param positions. A successful public load
        resets these diagnostics; rejected loads retain them. HOLD may follow
        earlier leaf writes/clock advances and requires whole-state recovery.
        Primary timing is host wall; fallback timing includes selected-device
        transfer completion. Timers are not independent additive GPU costs.
        """
        per_leaf = {key: asdict(value) for key, value in
                    getattr(self, "_dense_profile_leaf_counters", {}).items()}
        aggregate = {key: value for key, value in asdict(Counters()).items()
                     if key != "last_fallback"}
        for counters in per_leaf.values():
            for key in aggregate:
                aggregate[key] += counters[key]
        return {"profile": self.dense_profile, "aggregate": aggregate,
                "per_leaf": per_leaf, "serialized": False,
                "reset_on_successful_load": True}

    def set_sampled_rows(self, table, rows):
        """Record actual sampled indices, never infer ownership from gradients."""
        group = next((g for g in self.param_groups if any(p is table for p in g["params"])), None)
        if group is None:
            raise ValueError("sampled table is not owned by this optimizer")
        if group["algorithm"] != "rownorm":
            return
        if not isinstance(rows, torch.Tensor) or rows.dtype != torch.long or rows.ndim != 1:
            raise ValueError("sampled rows must be a one-dimensional int64 tensor")
        rows = rows.detach().to(device=table.device)
        if rows.numel() and bool(((rows < 0) | (rows >= len(table))).any()):
            raise ValueError("sampled row index outside the prior table")
        previous = self._sampled_rows.get(table)
        self._sampled_rows[table] = torch.unique(rows if previous is None else torch.cat((previous, rows)))

    def clear_sampled_rows(self):
        """Discard an aborted update's row ownership."""
        self._sampled_rows.clear()

    def _clear_pending(self):
        """Drop wrapper-bound per-step inputs; the base optimizer binds none."""
        self._origin_norm = None
        if getattr(self, "_t1c_grad_deconflict", 0.0) > 0.0:
            from .._t1_coupling.deconflict import clear_generator_deconflict_captures
            clear_generator_deconflict_captures(
                p for g in self.param_groups if g.get("role") == "generator" for p in g["params"]
            )

    def bind_origin_sample(self, sample):
        """Bind the latest generated sample to evaluate origin proximity for velocity damping."""
        if torch.is_tensor(sample) and sample.numel():
            self._origin_norm = float(sample.detach().norm(dim=-1).mean())
        else:
            self._origin_norm = None

    def abort_pending(self):
        """Discard every caller-bound input of a step that will not happen.

        Clears sampled-row ownership and any wrapper-bound protected losses,
        protected values/evaluator or finite-cap panels, so the next step can
        be bound afresh. Parameters and optimizer state are left untouched.
        """
        self._clear_pending()
        self.clear_sampled_rows()
        self._origin_norm = None

    @torch.no_grad()
    def _propose_adjust_commit(self, propose, adjust=None, *, check=None):
        """Shared wrapper step: check -> propose (base update) -> adjust -> commit.

        ``check()`` validates bound inputs, ``propose()`` runs the base update
        and returns the step result, and ``adjust(parameters, originals)`` may
        rewrite the proposed tensors in place. Success clears wrapper-bound
        pending inputs exactly as each wrapper always did. Any exception aborts
        the step via ``abort_pending()``, so later steps and ``state_dict()``
        work. A failing ``adjust`` restores the pre-step parameters (as the
        wrappers always did). A failing base update is NOT rolled back: tensors
        and optimizer state it already advanced (moments, step clocks,
        observation records) stay as they are; only the pending inputs go.
        """
        parameters = [p for group in self.param_groups for p in group["params"]]
        originals = [p.detach().clone() for p in parameters]
        try:
            if check is not None:
                check()
            result = propose()
            if adjust is not None:
                try:
                    adjust(parameters, originals)
                except BaseException:
                    for parameter, original in zip(parameters, originals):
                        parameter.copy_(original)
                    raise
        except BaseException:
            self.abort_pending()
            raise
        self._clear_pending()
        return result

    def sampled_rows_for(self, table):
        """Return a read-only copy of the pending step's sampled row IDs."""
        rows = self._sampled_rows.get(table)
        return None if rows is None else rows.detach().clone()

    @staticmethod
    def _player(role):
        return "prior" if role in ("prior", "table") else ("critic" if role == "critic" else "generator")

    def _conv_batch_solver(self, device, largest_channel):
        """Name the batched per-offset kernel solver for this parameter, or None.

        Preserves the historical branch order exactly: small-channel batched
        SVD first, then the nonpolar (Frobenius/quintic) hybrid rules, then
        Newton-Schulz; every batched path is CUDA-only. ``None`` selects the
        per-matrix loop (exact polar, or the nonpolar rules' small-kernel
        fallback), which is also every CPU path.
        """
        if device.type != "cuda":
            return None
        if self.svd_backend == "batched" and largest_channel <= 32:
            return "batched_svd"
        if largest_channel <= 32:
            return None
        if self.convolution_rule == "frobenius":
            return "frobenius"
        if self.convolution_rule != "polar":
            return "quintic_graph" if self.svd_backend == "batched" else "quintic"
        if self.svd_backend == "newton_schulz":
            return "newton_schulz"
        return None

    def _apply_conv_batch(self, solver, parameter, gradient, direction, metadata, *, rate, factor, eps):
        """Apply one batched per-offset kernel update with the named solver.

        A slice is skipped (left fixed) when its current gradient or direction
        is below ``eps``. The skip uses ``torch.where`` rather than a product,
        so a skipped slice stays fixed even when an extreme, dtype-underflowing
        smoothing value makes its unused solver output undefined (NaN * 0 is NaN).
        """
        gradient_batch = _convolution_batch(gradient, metadata)
        direction_batch = _convolution_batch(direction, metadata)
        update = _CONV_BATCH_SOLVERS[solver](self, direction_batch)
        active = ((gradient_batch.norm(dim=(-2, -1)) >= eps)
                  & (direction_batch.norm(dim=(-2, -1)) >= eps))
        update = torch.where(active[..., None, None], update, 0.)
        if metadata["layout"] == "conv_transpose2d_in_out":
            update = update.permute(0, 4, 3, 1, 2)
        else:
            update = update.permute(0, 3, 4, 1, 2)
        parameter.add_(update.reshape_as(parameter), alpha=-rate * factor)

    @torch.no_grad()
    def step(self, closure=None):
        self._validate_dense_profile_parameters()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        # Fail before mutating any parameters if ownership is absent or the
        # chosen rule cannot consume a gradient.
        for group in self.param_groups:
            if "dualnorm_convolution" in group:
                _validate_convolution_group(group, self.convolution_rule)
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                if parameter.grad.is_sparse or parameter.grad.is_complex():
                    raise ValueError("normalized optimizers require dense real gradients")
                if (group["algorithm"] == "rownorm" and group["sampled_rows_required"]
                        and parameter not in self._sampled_rows):
                    raise ValueError("row-normalized prior updates require actual sampled rows")
        norms = {}
        for group in self.param_groups:
            if group["algorithm"] == "nsgda_global":
                player = self._player(group["role"])
                for parameter in group["params"]:
                    if parameter.grad is not None:
                        squared = parameter.grad.square().sum()
                        norms[player] = squared if player not in norms else norms[player] + squared
        norms = {player: value.sqrt() for player, value in norms.items()}
        origin_norm = getattr(self, "_origin_norm", None)
        origin_damping = 1.0
        if origin_norm is not None and origin_norm < 0.05:
            origin_damping = min(1.0, origin_norm / 0.05)
        pending_cpu_polar = []
        pending_cuda_gram_polar = []
        empf_step_scale = float(getattr(getattr(self, "_empf_record", None), "_step_scale", 1.0))
        unified_rec = getattr(
            self,
            "_unified_v11_record",
            getattr(self, "_unified_v4_record", getattr(self, "_unified_record", None)),
        )
        if unified_rec is not None:
            # Symmetric G + D conditional equilibrium damping for unified (prevents critic overdrive on t1_q0):
            rgdt_th_damp = 1.0
            rgdt_step_scale = float(getattr(unified_rec, "_step_scale", 1.0))
        else:
            rgdt_rec = getattr(self, "_rgdt_record", None)
            rgdt_th = float(getattr(rgdt_rec, "_thermal_scale", 1.0))
            has_enc_role = getattr(self, "critic", None) is None and any(
                g.get("role") == "encoder" for g in self.param_groups
            )
            rgdt_th_damp = rgdt_th if (has_enc_role and rgdt_th < 1.0) else 1.0
            rgdt_step_scale = (
                float(getattr(rgdt_rec, "_step_scale", 1.0)) * rgdt_th_damp
                if (getattr(self, "critic", None) is None or getattr(rgdt_rec, "rgdt_cond_initialized", False))
                else 1.0
            )
        rhbi_damp = float(getattr(self, "_rhbi_step_damp", 0.0))
        active_rec = getattr(self, "_t1c_record", None) or getattr(self, "_rhbi_record", None)
        if rhbi_damp > 0.0:
            rhbi_s = float(getattr(active_rec, "_thermal_scale", 1.0)) if active_rec is not None else 1.0
            u_log = min(1.0, max(0.0, -math.log10(max(1e-6, rhbi_s)) * (1.0 / 6.0)))
            u_log2 = u_log * u_log
            rhbi_step_scale = 1.0 - rhbi_damp * (u_log2 * u_log2)
        else:
            rhbi_step_scale = 1.0
        rhbi_cond_damp = float(getattr(self, "_rhbi_cond_step_damp", 0.0))
        if (
            rhbi_cond_damp > 0.0
            and unified_rec is None
            and getattr(self, "critic", None) is None
            and active_rec is not None
        ):
            cond_init = bool(
                getattr(active_rec, "t1c_cond_initialized", False)
                or getattr(active_rec, "rhbi_cond_initialized", False)
            )
            if cond_init:
                cond_val = (
                    getattr(active_rec, "t1c_cond_ema", 1.0)
                    if getattr(active_rec, "t1c_cond_initialized", False)
                    else getattr(active_rec, "rhbi_cond_ema", 1.0)
                )
                r_cond_ema = max(0.0, float(cond_val))
                u_cond = min(1.0, max(0.0, (0.028 - r_cond_ema) / 0.016))
                s_cond = u_cond * u_cond * (3.0 - 2.0 * u_cond)
                rhbi_step_scale *= 1.0 - rhbi_cond_damp * s_cond
        raw_deconflict = float(getattr(self, "_t1c_grad_deconflict", 0.0))
        if active_rec is not None:
            disc_gate = float(getattr(active_rec, "_t1c_disc_gate", 0.0))
            if hasattr(active_rec, "_t1c_disc_gate"):
                active_rec._t1c_disc_gate = 0.0
        else:
            disc_gate = 1.0
        t1c_deconflict_blend = raw_deconflict * disc_gate
        for group_index, group in enumerate(self.param_groups):
            algorithm, base_rate, eps = group["algorithm"], group["lr"], group["eps"]
            is_generator = group.get("role") == "generator"
            for parameter_index, parameter in enumerate(group["params"]):
                gradient = parameter.grad
                if gradient is None or algorithm == "adam":
                    continue
                state = self.state[parameter]
                state["step"] = state.get("step", 0) + 1
                rate = (
                    base_rate
                    * empf_step_scale
                    * rgdt_step_scale
                    * rhbi_step_scale
                    * (origin_damping if (is_generator and state["step"] > 80) else 1.0)
                )
                if algorithm == "sgda":
                    parameter.add_(gradient, alpha=-rate)
                elif algorithm == "nsgda_global":
                    parameter.add_(gradient / (norms[self._player(group["role"])] + eps), alpha=-rate)
                elif algorithm == "nsgda_layer":
                    parameter.add_(gradient / (gradient.norm() + eps), alpha=-rate)
                elif algorithm == "ada_nsgda":
                    if "exp_avg_sq" not in state:
                        state["exp_avg_sq"] = torch.zeros_like(parameter)
                        if group["amsgrad"]:
                            state["max_exp_avg_sq"] = torch.zeros_like(parameter)
                    beta2 = group["betas"][1]
                    second = state["exp_avg_sq"]
                    second.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                    if group["amsgrad"]:
                        torch.maximum(state["max_exp_avg_sq"], second, out=state["max_exp_avg_sq"])
                        second = state["max_exp_avg_sq"]
                    adam_direction = gradient / ((second / (1 - beta2 ** state["step"])).sqrt() + eps)
                    parameter.add_(gradient / (gradient.norm() + eps) * adam_direction.norm(), alpha=-rate)
                elif algorithm == "rownorm":
                    rows = (self._sampled_rows[parameter] if group["sampled_rows_required"]
                            else torch.arange(len(parameter), device=parameter.device))
                    selected = gradient[rows]
                    norm = selected.norm(dim=1, keepdim=True)
                    eff_smooth = self.smoothing
                    if eff_smooth and getattr(self, "_rgdt_record", None) is not None and len(rows) > 128:
                        eff_smooth = eff_smooth * (128.0 / float(len(rows)))
                    denominator = (torch.hypot(norm, torch.full_like(norm, eff_smooth))
                                   if eff_smooth else norm + eps)
                    update = selected / denominator
                    parameter.index_add_(0, rows, update, alpha=-rate)
                elif algorithm == "dualnorm":
                    direction = gradient
                    if self.momentum:
                        if "momentum_buffer" not in state:
                            state["momentum_buffer"] = torch.zeros_like(parameter)
                        direction = state["momentum_buffer"]
                        direction.mul_(self.momentum).add_(gradient)
                    if "dualnorm_convolution" in group:
                        metadata = group["dualnorm_convolution"]
                        factor = math.sqrt(metadata["out_channels"] / metadata["in_channels"])
                        factor /= math.prod(metadata["kernel_size"])
                        largest_channel = max(metadata["in_channels"], metadata["out_channels"]) // metadata["groups"]
                        solver = self._conv_batch_solver(parameter.device, largest_channel)
                        if solver is not None:
                            self._apply_conv_batch(solver, parameter, gradient, direction, metadata,
                                                   rate=rate, factor=factor, eps=eps)
                            continue
                        matrices = zip(_convolution_matrices(parameter, metadata),
                                       _convolution_matrices(gradient, metadata),
                                       _convolution_matrices(direction, metadata))
                        for weight_matrix, gradient_matrix, direction_matrix in matrices:
                            # Mirror the dense rule per channel matrix: a zero
                            # current slice does not move on stale momentum.
                            if bool(gradient_matrix.norm() < eps) or bool(direction_matrix.norm() < eps):
                                continue
                            update = (polar_factor(direction_matrix, smoothing=self.smoothing)
                                      if self.svd_backend in ("native", "newton_schulz", "batched") else
                                      polar_factor(direction_matrix, smoothing=self.smoothing,
                                                   backend=self.svd_backend))
                            weight_matrix.add_(update, alpha=-rate * factor)
                    elif parameter.ndim == 2 and self.dense_profile == CPU_POLAR_DENSE_PROFILE:
                        if is_generator and t1c_deconflict_blend > 0.0 and getattr(parameter, "_t1c_last_act", None) is not None:
                            if bool(gradient.norm() < eps) or (direction is not gradient and bool(direction.norm() < eps)):
                                parameter._t1c_last_act = None
                                continue
                            from .._t1_coupling.deconflict import deconflicted_polar_step
                            factor = math.sqrt(max(1., parameter.shape[0] / parameter.shape[1]))
                            def _cpu_polar_fn(mat):
                                u_c = polar_factor(mat.detach().cpu(), smoothing=self.smoothing)
                                return u_c.to(device=mat.device, dtype=mat.dtype)
                            update = deconflicted_polar_step(
                                parameter, direction, _cpu_polar_fn, blend=t1c_deconflict_blend
                            )
                            if update is not None:
                                parameter.add_(update, alpha=-rate * factor)
                                continue
                        elif hasattr(parameter, "_t1c_last_act"):
                            parameter._t1c_last_act = None
                        if parameter.device.type == "cpu":
                            if float(gradient.norm()) < eps or float(direction.norm()) < eps:
                                continue
                            factor = math.sqrt(max(1., parameter.shape[0] / parameter.shape[1]))
                            update = polar_factor(direction, smoothing=self.smoothing)
                            parameter.add_(update, alpha=-rate * factor)
                        elif (
                            parameter.device.type == "cuda"
                            and parameter.dtype == torch.float32
                            and min(parameter.shape) >= _BATCHED_GRAM_MIN_DIM
                        ):
                            pending_cuda_gram_polar.append((parameter, gradient, direction, rate, eps))
                        else:
                            pending_cpu_polar.append((parameter, gradient, direction, rate, eps))
                    elif parameter.ndim == 2:
                        has_t1c_act = (
                            is_generator
                            and t1c_deconflict_blend > 0.0
                            and getattr(parameter, "_t1c_last_act", None) is not None
                        )
                        if (
                            not has_t1c_act
                            and self.dense_profile == "default"
                            and self.svd_backend in ("native", "batched")
                            and parameter.device.type == "cuda"
                            and parameter.dtype == torch.float32
                            and min(parameter.shape) >= _BATCHED_GRAM_MIN_DIM
                        ):
                            if hasattr(parameter, "_t1c_last_act"):
                                parameter._t1c_last_act = None
                            pending_cuda_gram_polar.append((parameter, gradient, direction, rate, eps))
                            continue
                        if bool(gradient.norm() < eps) or (direction is not gradient and bool(direction.norm() < eps)):
                            if hasattr(parameter, "_t1c_last_act"):
                                parameter._t1c_last_act = None
                            continue
                        factor = math.sqrt(max(1., parameter.shape[0] / parameter.shape[1]))
                        update = None
                        if has_t1c_act:
                            from .._t1_coupling.deconflict import deconflicted_polar_step
                            if (
                                self.dense_profile == NEWTON_SCHULZ_DENSE_PROFILE
                                or (
                                    self.dense_profile == NEWTON_SCHULZ_HYBRID_DENSE_PROFILE
                                    and min(parameter.shape) >= 64
                                    and max(parameter.shape) >= 128
                                )
                            ):
                                def _polar_fn(mat):
                                    if parameter.device.type == "cuda":
                                        if not hasattr(self, "_newton_graphs"):
                                            self._newton_graphs = _PolarGraphCache()
                                        return _newton_schulz_polar(mat, smoothing=self.smoothing, cache=self._newton_graphs)
                                    return _newton_schulz_polar(mat, smoothing=self.smoothing)
                            elif self.svd_backend in ("native", "newton_schulz", "batched"):
                                def _polar_fn(mat):
                                    return polar_factor(mat, smoothing=self.smoothing) if self.smoothing else polar_factor(mat)
                            else:
                                def _polar_fn(mat):
                                    return polar_factor(mat, smoothing=self.smoothing, backend=self.svd_backend)
                            update = deconflicted_polar_step(
                                parameter, direction, _polar_fn, blend=t1c_deconflict_blend
                            )
                        if update is not None:
                            pass
                        elif self.dense_profile == GRAM_DENSE_PROFILE:
                            update = guarded_gram_polar(direction, smoothing=self.smoothing)
                        elif self.dense_profile == FALLBACK_DENSE_PROFILE:
                            if not hasattr(self, "_dense_profile_leaf_counters"):
                                self._dense_profile_leaf_counters = {}
                            counters = self._dense_profile_leaf_counters.setdefault(
                                f"{group_index}:{parameter_index}", Counters())
                            update = svd_fallback_polar(direction, smoothing=self.smoothing,
                                                            counters=counters)
                        elif (self.dense_profile == NEWTON_SCHULZ_DENSE_PROFILE
                              or (self.dense_profile == NEWTON_SCHULZ_HYBRID_DENSE_PROFILE
                                  and min(parameter.shape) >= 64
                                  and max(parameter.shape) >= 128)):
                            if parameter.device.type == "cuda":
                                if not hasattr(self, "_newton_graphs"):
                                    self._newton_graphs = _PolarGraphCache()
                                update = _newton_schulz_polar(direction, smoothing=self.smoothing,
                                                              cache=self._newton_graphs)
                            else:
                                update = _newton_schulz_polar(direction, smoothing=self.smoothing)
                        elif self.svd_backend in ("native", "newton_schulz", "batched"):
                            update = (polar_factor(direction, smoothing=self.smoothing)
                                      if self.smoothing else polar_factor(direction))
                        else:
                            update = polar_factor(direction, smoothing=self.smoothing,
                                                  backend=self.svd_backend)
                        parameter.add_(update, alpha=-rate * factor)
                    else:
                        norm = direction.norm()
                        if self.smoothing:
                            cache = getattr(self, "_smoothing_scalars", None)
                            if cache is None:
                                cache = self._smoothing_scalars = {}
                            s_key = (norm.device, norm.dtype, self.smoothing)
                            s_val = cache.get(s_key)
                            if s_val is None:
                                s_val = cache[s_key] = norm.new_tensor(self.smoothing)
                            denominator = torch.hypot(norm, s_val)
                        else:
                            denominator = norm + eps
                        parameter.add_(direction / denominator, alpha=-rate)
        if pending_cuda_gram_polar:
            by_shape = {}
            for item in pending_cuda_gram_polar:
                param = item[0]
                by_shape.setdefault((param.device, tuple(param.shape)), []).append(item)
            for (dev, _shape), items in by_shape.items():
                dirs = torch.stack([direc for _, _, direc, _, _ in items], dim=0)
                dir_norms = dirs.norm(dim=(-2, -1))
                if any(grad is not direc for _, grad, direc, _, _ in items):
                    grad_norms = torch.stack([grad for _, grad, _, _, _ in items], dim=0).norm(dim=(-2, -1))
                else:
                    grad_norms = dir_norms
                eps_vec = dir_norms.new_tensor([eps_val for _, _, _, _, eps_val in items])
                # Use `<` rather than `>=` so NaN gradients are never skipped and
                # faithfully propagate LinAlgError through the fallback SVD path.
                skip = (grad_norms < eps_vec) | (dir_norms < eps_vec)
                active_idx = [idx for idx, skipped in enumerate(skip.tolist()) if not skipped]
                if not active_idx:
                    continue
                active_dirs = dirs if len(active_idx) == len(items) else dirs[active_idx]
                updates, ok = _batched_cuda_gram_polar(active_dirs, smoothing=self.smoothing)
                ok_list = ok.tolist()
                for batch_pos, item_idx in enumerate(active_idx):
                    param, _grad, direc, rate, _eps_val = items[item_idx]
                    factor = math.sqrt(max(1., param.shape[0] / param.shape[1]))
                    if updates is not None and ok_list[batch_pos]:
                        update = updates[batch_pos]
                    elif self.dense_profile == CPU_POLAR_DENSE_PROFILE:
                        update = polar_factor(
                            direc.detach().cpu(), smoothing=self.smoothing
                        ).to(device=dev, dtype=param.dtype)
                    else:
                        update = (polar_factor(direc, smoothing=self.smoothing)
                                  if self.smoothing else polar_factor(direc))
                    param.add_(update, alpha=-rate * factor)
        if pending_cpu_polar:
            by_stream = {}
            for item in pending_cpu_polar:
                param = item[0]
                by_stream.setdefault((param.device, param.dtype), []).append(item)
            for (dev, dtype), items in by_stream.items():
                flat_parts, slices, offset = [], [], 0
                for param, grad, direc, rate, eps_val in items:
                    numel = direc.numel()
                    flat_parts.append(direc.reshape(-1))
                    d_slice = (offset, offset + numel)
                    offset += numel
                    if grad is direc:
                        g_slice = d_slice
                    else:
                        flat_parts.append(grad.reshape(-1))
                        g_slice = (offset, offset + numel)
                        offset += numel
                    slices.append((param, d_slice, g_slice, rate, eps_val))
                host_buf = torch.cat(flat_parts).cpu()
                upd_parts, upd_targets = [], []
                for param, (d0, d1), (g0, g1), rate, eps_val in slices:
                    d_cpu = host_buf[d0:d1].view(param.shape)
                    g_cpu = d_cpu if d0 == g0 else host_buf[g0:g1].view(param.shape)
                    if float(g_cpu.norm()) < eps_val or float(d_cpu.norm()) < eps_val:
                        continue
                    factor = math.sqrt(max(1., param.shape[0] / param.shape[1]))
                    u_cpu = polar_factor(d_cpu, smoothing=self.smoothing)
                    upd_parts.append(u_cpu.reshape(-1))
                    upd_targets.append((param, rate * factor))
                if upd_parts:
                    dev_upd = torch.cat(upd_parts).to(device=dev, dtype=dtype)
                    u_off = 0
                    for param, scaled_rate in upd_targets:
                        numel = param.numel()
                        param.add_(dev_upd[u_off:u_off + numel].view_as(param), alpha=-scaled_rate)
                        u_off += numel
        if self._adam is not None:
            if rgdt_th_damp < 1.0:
                saved_lrs = [ag["lr"] for ag in self._adam.param_groups]
                for ag in self._adam.param_groups:
                    ag["lr"] = ag["lr"] * rgdt_th_damp
                try:
                    self._adam.step()
                finally:
                    for ag, lr0 in zip(self._adam.param_groups, saved_lrs):
                        ag["lr"] = lr0
            else:
                self._adam.step()
        self.clear_sampled_rows()
        self._origin_norm = None
        if t1c_deconflict_blend > 0.0:
            from .._t1_coupling.deconflict import clear_generator_deconflict_captures
            clear_generator_deconflict_captures(
                p for g in self.param_groups if g.get("role") == "generator" for p in g["params"]
            )
        if hasattr(self, "record"):
            self.record.record_step(self)
        return loss

    def state_dict(self):
        result = super().state_dict()
        result["dualnorm"] = {
            "schema": 1, "family": self.family, "momentum": self.momentum,
            "sampled_rows": [self._sampled_rows.get(group["params"][0])
                             if group["algorithm"] == "rownorm" else None
                             for group in self.param_groups],
        }
        if self.smoothing:
            result["dualnorm"]["smoothing"] = self.smoothing
        if self.convolution != "none":
            result["dualnorm"]["convolution"] = self.convolution
        if self.convolution_rule != "polar":
            result["dualnorm"]["convolution_rule"] = self.convolution_rule
        if self.svd_backend != "native":
            result["dualnorm"]["svd_backend"] = self.svd_backend
        if self.svd_backend == "newton_schulz":
            result["dualnorm"]["solver_version"] = _NEWTON_SCHULZ_VERSION
        if self.svd_backend == "batched":
            result["dualnorm"]["solver_version"] = _BATCHED_SVD_VERSION
        if self.dense_profile != "default":
            result["dualnorm"]["dense_profile"] = self.dense_profile
        if hasattr(self, "record"):
            result["regularizer"] = {"optimizer_family": self.family,
                                     "record": self.record.state_dict(), "ema": None, "guard": None}
        return result

    def validate_state_dict(self, saved):
        """Fail closed on recipe/role changes and malformed update histories."""
        expected_keys = {"state", "param_groups", "dualnorm"}
        if hasattr(self, "record"):
            expected_keys.add("regularizer")
        if not isinstance(saved, dict) or saved.keys() != expected_keys:
            raise ValueError("invalid normalized optimizer checkpoint schema")
        meta = saved["dualnorm"]
        if isinstance(meta, dict) and meta.get("dense_profile", "default") != self.dense_profile:
            raise ValueError("checkpoint optimizer dense profile differs")
        expected_meta = {"schema", "family", "momentum", "sampled_rows"}
        if self.smoothing:
            expected_meta.add("smoothing")
        if self.convolution != "none":
            expected_meta.add("convolution")
        if self.convolution_rule != "polar":
            expected_meta.add("convolution_rule")
        if self.svd_backend != "native":
            expected_meta.add("svd_backend")
        if self.svd_backend == "newton_schulz":
            expected_meta.add("solver_version")
            if not isinstance(meta, dict) or meta.get("solver_version") != _NEWTON_SCHULZ_VERSION:
                raise ValueError("checkpoint Newton-Schulz solver version differs")
        if self.svd_backend == "batched":
            expected_meta.add("solver_version")
            if not isinstance(meta, dict) or meta.get("solver_version") != _BATCHED_SVD_VERSION:
                raise ValueError("checkpoint batched SVD version differs")
        if self.dense_profile != "default":
            expected_meta.add("dense_profile")
        if (not isinstance(meta, dict) or set(meta) != expected_meta
                or meta["schema"] != 1 or meta["family"] != self.family or meta["momentum"] != self.momentum):
            raise ValueError("checkpoint normalized optimizer family or momentum differs")
        if meta.get("smoothing", 0.) != self.smoothing:
            raise ValueError("checkpoint optimizer smoothing differs")
        if meta.get("convolution", "none") != self.convolution:
            raise ValueError("checkpoint optimizer convolution differs")
        if meta.get("convolution_rule", "polar") != self.convolution_rule:
            raise ValueError("checkpoint optimizer convolution rule differs")
        if meta.get("svd_backend", "native") != self.svd_backend:
            raise ValueError("checkpoint optimizer SVD backend differs")
        if meta.get("dense_profile", "default") != self.dense_profile:
            raise ValueError("checkpoint optimizer dense profile differs")
        groups, values = saved["param_groups"], saved["state"]
        if (not isinstance(groups, list) or len(groups) != len(self.param_groups)
                or not isinstance(values, dict) or not isinstance(meta["sampled_rows"], list)
                or len(meta["sampled_rows"]) != len(groups)):
            raise ValueError("invalid normalized optimizer groups")
        seen = set()
        for index, (actual, group) in enumerate(zip(self.param_groups, groups)):
            if "dualnorm_convolution" in actual:
                _validate_convolution_group(actual, self.convolution_rule)
            if not isinstance(group, dict) or set(group) != set(actual) or not isinstance(group.get("params"), list):
                raise ValueError("invalid normalized optimizer group fields")
            if len(group["params"]) != len(actual["params"]):
                raise ValueError("checkpoint normalized optimizer group sizes differ")
            for key in set(actual) - {"params", "lr"}:
                if group[key] != actual[key]:
                    raise ValueError(f"checkpoint normalized optimizer group {key} differs")
            if isinstance(group["lr"], bool) or not math.isfinite(group["lr"]) or group["lr"] < 0:
                raise ValueError("invalid normalized optimizer step size")
            rows = meta["sampled_rows"][index]
            if rows is not None:
                if (actual["algorithm"] != "rownorm" or not isinstance(rows, torch.Tensor)
                        or rows.dtype != torch.long or rows.ndim != 1
                        or (rows.numel() and (bool((rows < 0).any()) or bool((rows >= len(actual["params"][0])).any())))
                        or len(torch.unique(rows)) != len(rows)):
                    raise ValueError("invalid checkpoint sampled rows")
            for identifier, parameter in zip(group["params"], actual["params"]):
                if type(identifier) is not int or identifier in seen:
                    raise ValueError("invalid normalized optimizer parameter IDs")
                seen.add(identifier)
                state = values.get(identifier, {})
                if not isinstance(state, dict):
                    raise ValueError("invalid normalized optimizer parameter history")
                if not state:
                    continue
                algorithm = actual["algorithm"]
                required = {"step"}
                if algorithm == "adam":
                    required = {"step", "exp_avg", "exp_avg_sq"}
                elif algorithm == "ada_nsgda":
                    required = {"step", "exp_avg_sq"}
                elif algorithm == "dualnorm" and self.momentum:
                    required.add("momentum_buffer")
                if algorithm in ("adam", "ada_nsgda") and actual["amsgrad"]:
                    required.add("max_exp_avg_sq")
                if state.keys() != required:
                    raise ValueError("invalid normalized optimizer history fields")
                for key in required - {"step"}:
                    tensor = state[key]
                    if (not isinstance(tensor, torch.Tensor) or tensor.shape != parameter.shape
                            or tensor.dtype != parameter.dtype or not bool(torch.isfinite(tensor).all())):
                        raise ValueError(f"invalid normalized optimizer {key} tensor")
                    if key in ("exp_avg_sq", "max_exp_avg_sq") and bool((tensor < 0).any()):
                        raise ValueError("invalid negative second-moment history")
                if "step" in state:
                    step = state["step"]
                    if isinstance(step, torch.Tensor):
                        if step.numel() != 1 or not bool(torch.isfinite(step).all()) or bool(step < 0) or bool(step != step.floor()):
                            raise ValueError("invalid normalized optimizer step count")
                    elif type(step) is not int or step < 0:
                        raise ValueError("invalid normalized optimizer step count")
        if not values.keys() <= seen:
            raise ValueError("unknown normalized optimizer parameter history")
        if hasattr(self, "record"):
            regularizer = saved["regularizer"]
            if (not isinstance(regularizer, dict) or set(regularizer) != {"optimizer_family", "record", "ema", "guard"}
                    or regularizer["optimizer_family"] != self.family
                    or regularizer["ema"] is not None or regularizer["guard"] is not None):
                raise ValueError("invalid normalized critic observer")
            record = regularizer["record"]
            if hasattr(self.record, "base_state"):
                record = self.record.base_state(record)
            if not isinstance(record, dict) or set(record) != set(CriticStepRecord.KEYS):
                raise ValueError("invalid normalized critic record")
            if record["anchor_started"] is not False or any(type(record[k]) is not int or record[k] < 0 for k in ("calls", "observed_steps")):
                raise ValueError("invalid normalized critic counters")
            for key in ("lr_max", "lr_last"):
                rate = record[key]
                if key == "lr_last" and rate is None:
                    continue
                if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate < 0:
                    raise ValueError("invalid normalized critic learning-rate record")

    def load_state_dict(self, state):
        self.validate_state_dict(state)
        state = deepcopy(state)
        metadata = state.pop("dualnorm")
        regularizer = state.pop("regularizer", None)
        super().load_state_dict(state)
        self.__dict__.pop("_newton_graphs", None)
        self.__dict__.pop("_quintic_graphs", None)
        self._refresh_adam()
        self.clear_sampled_rows()
        for group, rows in zip(self.param_groups, metadata["sampled_rows"]):
            if rows is not None:
                self.set_sampled_rows(group["params"][0], rows)
        if regularizer is not None:
            self.record.load_state_dict(regularizer["record"])
            if hasattr(self.record, "restore_device_state"):
                self.record.restore_device_state(self.param_groups[0]["params"][0].device)

        self._dense_profile_leaf_counters = {}


def make_normalized_optimizer(recipe, params, *, critic=None, **options):
    """Recipe factory plus the same observation-only penalty metadata as Adam."""
    # Materialize once: a generator must survive the role probe below, and
    # plain tensors (no group dicts) default to the generator role.
    params = list(params)
    if recipe.optimizer_family == "t4_equil":
        from .._t4_arch import T4EquilibratedOptimizer
        optimizer = T4EquilibratedOptimizer(params, **options)
    elif recipe.optimizer_family == "unified_equil":
        from .._unified_v4 import UnifiedV4EquilibratedOptimizer
        optimizer = UnifiedV4EquilibratedOptimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            **options,
        )
    elif recipe.optimizer_family == "unified_v11_equil":
        from .._unified_v11 import UnifiedV11EquilibratedOptimizer
        optimizer = UnifiedV11EquilibratedOptimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "r4_mp_no_ns":
        from .._r4_ablation import R4MPNoNSOptimizer
        optimizer = R4MPNoNSOptimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            **options,
        )
    elif recipe.optimizer_family == "r4_no_secant_band":
        from .._r4_ablation import R4NoSecantBandOptimizer
        optimizer = R4NoSecantBandOptimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            **options,
        )
    elif recipe.optimizer_family == "law4_energy_v1":
        from .._law4_energy import Law4EnergyOptimizer
        optimizer = Law4EnergyOptimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "law4_energy_v2":
        from .._law4_energy import Law4EnergyV2Optimizer
        optimizer = Law4EnergyV2Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "law4_energy_v3":
        from .._law4_energy import Law4EnergyV3Optimizer
        optimizer = Law4EnergyV3Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "law4_energy_v4":
        from .._law4_energy import Law4EnergyV4Optimizer
        optimizer = Law4EnergyV4Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "law4_energy_v5":
        from .._law4_energy import Law4EnergyV5Optimizer
        optimizer = Law4EnergyV5Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "law4_energy_v6":
        from .._law4_energy import Law4EnergyV6Optimizer
        optimizer = Law4EnergyV6Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "law4_energy_v7":
        from .._law4_energy import Law4EnergyV7Optimizer
        optimizer = Law4EnergyV7Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "law4_energy_v8":
        from .._law4_energy import Law4EnergyV8Optimizer
        optimizer = Law4EnergyV8Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "law4_energy_v9":
        from .._law4_energy import Law4EnergyV9Optimizer
        optimizer = Law4EnergyV9Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "law4_energy_v10":
        from .._law4_energy import Law4EnergyV10Optimizer
        optimizer = Law4EnergyV10Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "law4_energy_v11":
        from .._law4_energy import Law4EnergyV11Optimizer
        optimizer = Law4EnergyV11Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "unified_v12_equil":
        from .._unified_v12 import UnifiedV12Optimizer
        optimizer = UnifiedV12Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "unified_v14_equil":
        from .._unified_v14 import UnifiedV14Optimizer
        optimizer = UnifiedV14Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "unified_v15_equil":
        from .._unified_v15 import UnifiedV15Optimizer
        optimizer = UnifiedV15Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "unified_v16_equil":
        from .._unified_v16 import UnifiedV16Optimizer
        optimizer = UnifiedV16Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "unified_v17_equil":
        from .._unified_v17 import UnifiedV17Optimizer
        optimizer = UnifiedV17Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "unified_v18_equil":
        from .._unified_v18 import UnifiedV18Optimizer
        optimizer = UnifiedV18Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "unified_v19_equil":
        from .._unified_v19 import UnifiedV19Optimizer
        optimizer = UnifiedV19Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "unified_v20_equil":
        from .._unified_v20 import UnifiedV20Optimizer
        optimizer = UnifiedV20Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "unified_v21_equil":
        from .._unified_v21 import UnifiedV21Optimizer
        optimizer = UnifiedV21Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "unified_v22_equil":
        from .._unified_v22 import UnifiedV22Optimizer
        optimizer = UnifiedV22Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            **options,
        )
    elif recipe.optimizer_family == "axiom":
        from .._axiom.optimizer import AxiomOptimizer
        optimizer = AxiomOptimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            critic=critic,
            **options,
        )
    elif recipe.optimizer_family == "axiom_v7":
        from .._axiom_v7.optimizer import AxiomV7Optimizer
        optimizer = AxiomV7Optimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            critic=critic,
            **options,
        )
    elif recipe.optimizer_family == "wfr_core":
        from .._wfr_core.optimizer import WFRCoreOptimizer
        optimizer = WFRCoreOptimizer(
            params,
            smoothing=float(recipe.optimizer_smoothing),
            direction_blend=(critic is None and recipe.constraint_geometry_mode == "direction_blend"),
            critic=critic,
            **options,
        )
    else:
        optimizer_class = NormalizedOptimizer
        if critic is not None and recipe.critic_step_mode == "finite_cap":
            from .critic_cap import CriticCapOptimizer
            optimizer_class = CriticCapOptimizer
        if recipe.constraint_geometry_mode == "nonascent" and critic is None:
            from .constraint_geometry import ConstraintGeometryOptimizer
            optimizer_class = ConstraintGeometryOptimizer
        elif recipe.constraint_geometry_mode == "strict_progress" and critic is None:
            from .strict_progress import StrictProgressOptimizer
            optimizer_class = StrictProgressOptimizer
        elif recipe.constraint_geometry_mode == "direction_blend" and critic is None:
            from .direction_blend import DirectionBlendOptimizer
            optimizer_class = DirectionBlendOptimizer
        if recipe.prior_proximal_strength and recipe.prior_update == "learned" and critic is None:
            from .prior_proximal import proximal_optimizer_class
            if any(isinstance(group, dict) and group.get("role", "generator") in ("prior", "table")
                   for group in params):
                optimizer_class = proximal_optimizer_class(optimizer_class)
                options["prior_proximal_strength"] = recipe.prior_proximal_strength
        optimizer = optimizer_class(params, family=recipe.optimizer_family,
                                        momentum=recipe.optimizer_momentum,
                                        smoothing=recipe.optimizer_smoothing,
                                        convolution=recipe.optimizer_convolution,
                                        convolution_rule=recipe.optimizer_convolution_rule,
                                        svd_backend=recipe.optimizer_svd_backend,
                                        dense_profile=recipe.optimizer_dense_profile, **options)
    optimizer._rhbi_step_damp = float(getattr(recipe, "rhbi_step_damp", 0.0))
    optimizer._rhbi_cond_step_damp = float(getattr(recipe, "rhbi_cond_step_damp", 0.0))
    if critic is None:
        optimizer._t1c_grad_deconflict = float(getattr(recipe, "t1c_grad_deconflict", 0.0))
    if critic is not None:
        optimizer.critic = critic
        optimizer.ema_critic = optimizer.anchor = optimizer.guard = None
        formulation = recipe.effective_critic_formulation
        if formulation == "bispf":
            from ..bispf import _BISPFObserverStepRecord
            optimizer.record = _BISPFObserverStepRecord()
        elif formulation == "empf":
            from ..empf import _EMPFObserverStepRecord
            from .._empf.critic import _attach_empf_critic_hook
            optimizer.record = _EMPFObserverStepRecord()
            optimizer._empf_record = optimizer.record
            _attach_empf_critic_hook(critic, optimizer.record)
        elif formulation == "t2_secant":
            from ..t2_critic import _T2SecantObserverStepRecord, _attach_t2_critic_hook
            optimizer.record = _T2SecantObserverStepRecord()
            optimizer._empf_record = optimizer.record
            optimizer._t2_record = optimizer.record
            _attach_t2_critic_hook(critic, optimizer.record)
        elif formulation == "rhbi":
            from ..rhbi import _RHBIObserverStepRecord, _attach_rhbi_critic_hook
            optimizer.record = _RHBIObserverStepRecord()
            optimizer._rhbi_record = optimizer.record
            _attach_rhbi_critic_hook(critic, optimizer.record)
        elif formulation == "unified":
            from ..unified import _UnifiedObserverStepRecord, _attach_unified_critic_hook
            optimizer.record = _UnifiedObserverStepRecord()
            optimizer._unified_record = optimizer.record
            optimizer._t1c_record = optimizer.record
            optimizer._t2_record = optimizer.record
            _attach_unified_critic_hook(critic, optimizer.record)
        elif formulation in ("unified_v4", "r4_autograd_critic"):
            from ..unified_v4 import (
                _UnifiedV4ObserverStepRecord,
                _attach_unified_v4_critic_hook,
                collect_conv_layouts,
            )
            optimizer.record = _UnifiedV4ObserverStepRecord()
            optimizer._unified_v4_record = optimizer.record
            optimizer._unified_record = optimizer.record
            optimizer._t1c_record = optimizer.record
            optimizer._t2_record = optimizer.record
            if hasattr(optimizer, "_conv_layouts"):
                optimizer._conv_layouts.update(collect_conv_layouts((critic,)))
            _attach_unified_v4_critic_hook(critic, optimizer.record)
        elif formulation == "unified_v11":
            from ..unified_v11 import (
                _UnifiedV11ObserverStepRecord,
                _attach_unified_v11_critic_hook,
                collect_conv_layouts,
            )
            optimizer.record = _UnifiedV11ObserverStepRecord()
            optimizer._unified_v11_record = optimizer.record
            optimizer._unified_record = optimizer.record
            optimizer._t1c_record = optimizer.record
            optimizer._t2_record = optimizer.record
            if hasattr(optimizer, "_conv_layouts"):
                optimizer._conv_layouts.update(collect_conv_layouts((critic,)))
            _attach_unified_v11_critic_hook(critic, optimizer.record)
        elif formulation == "unified_v15":
            from .._unified_v15 import (
                _UnifiedV15ObserverStepRecord,
                _attach_unified_v15_critic_hook,
                collect_conv_layouts,
            )
            optimizer.record = _UnifiedV15ObserverStepRecord()
            optimizer._unified_v15_record = optimizer.record
            optimizer._unified_v11_record = optimizer.record
            optimizer._unified_record = optimizer.record
            optimizer._t1c_record = optimizer.record
            optimizer._t2_record = optimizer.record
            if hasattr(optimizer, "_conv_layouts"):
                optimizer._conv_layouts.update(collect_conv_layouts((critic,)))
            _attach_unified_v15_critic_hook(critic, optimizer.record)
        elif formulation == "unified_v16":
            from .._unified_v16 import (
                _UnifiedV16ObserverStepRecord,
                _attach_unified_v16_critic_hook,
                collect_conv_layouts,
            )
            optimizer.record = _UnifiedV16ObserverStepRecord()
            optimizer._unified_v16_record = optimizer.record
            optimizer._unified_v11_record = optimizer.record
            optimizer._unified_record = optimizer.record
            optimizer._t1c_record = optimizer.record
            optimizer._t2_record = optimizer.record
            if hasattr(optimizer, "_conv_layouts"):
                optimizer._conv_layouts.update(collect_conv_layouts((critic,)))
            _attach_unified_v16_critic_hook(critic, optimizer.record)
        elif formulation == "unified_v17":
            from .._unified_v17 import (
                _UnifiedV17ObserverStepRecord,
                _attach_unified_v17_critic_hook,
                collect_conv_layouts,
                collect_scalar_geometries,
            )
            optimizer.record = _UnifiedV17ObserverStepRecord()
            optimizer._unified_v17_record = optimizer.record
            optimizer._unified_v11_record = optimizer.record
            optimizer._unified_record = optimizer.record
            optimizer._t1c_record = optimizer.record
            optimizer._t2_record = optimizer.record
            if hasattr(optimizer, "_conv_layouts"):
                optimizer._conv_layouts.update(collect_conv_layouts((critic,)))
            if hasattr(optimizer, "_scalar_geometries"):
                optimizer._scalar_geometries.update(collect_scalar_geometries((critic,)))
            _attach_unified_v17_critic_hook(critic, optimizer.record)
        elif formulation == "unified_v18":
            from .._unified_v18 import (
                _UnifiedV18ObserverStepRecord,
                _attach_unified_v18_critic_hook,
                collect_conv_layouts,
                collect_scalar_geometries,
            )
            optimizer.record = _UnifiedV18ObserverStepRecord()
            optimizer._unified_v18_record = optimizer.record
            optimizer._unified_v11_record = optimizer.record
            optimizer._unified_record = optimizer.record
            optimizer._t1c_record = optimizer.record
            optimizer._t2_record = optimizer.record
            if hasattr(optimizer, "_conv_layouts"):
                optimizer._conv_layouts.update(collect_conv_layouts((critic,)))
            if hasattr(optimizer, "_scalar_geometries"):
                optimizer._scalar_geometries.update(collect_scalar_geometries((critic,)))
            _attach_unified_v18_critic_hook(critic, optimizer.record)
        elif formulation == "unified_v19":
            from .._unified_v19 import (
                _UnifiedV19ObserverStepRecord,
                _attach_unified_v19_critic_hook,
                collect_conv_layouts,
                collect_scalar_geometries,
            )
            optimizer.record = _UnifiedV19ObserverStepRecord()
            optimizer._unified_v19_record = optimizer.record
            optimizer._unified_v11_record = optimizer.record
            optimizer._unified_record = optimizer.record
            optimizer._t1c_record = optimizer.record
            optimizer._t2_record = optimizer.record
            if hasattr(optimizer, "_conv_layouts"):
                optimizer._conv_layouts.update(collect_conv_layouts((critic,)))
            if hasattr(optimizer, "_scalar_geometries"):
                optimizer._scalar_geometries.update(collect_scalar_geometries((critic,)))
            _attach_unified_v19_critic_hook(critic, optimizer.record)
        elif formulation == "unified_v20":
            from .._unified_v20 import (
                _UnifiedV20ObserverStepRecord,
                _attach_unified_v20_critic_hook,
                collect_conv_layouts,
                collect_scalar_geometries,
            )
            optimizer.record = _UnifiedV20ObserverStepRecord()
            optimizer._unified_v20_record = optimizer.record
            optimizer._unified_v11_record = optimizer.record
            optimizer._unified_record = optimizer.record
            optimizer._t1c_record = optimizer.record
            optimizer._t2_record = optimizer.record
            if hasattr(optimizer, "_conv_layouts"):
                optimizer._conv_layouts.update(collect_conv_layouts((critic,)))
            if hasattr(optimizer, "_scalar_geometries"):
                optimizer._scalar_geometries.update(collect_scalar_geometries((critic,)))
            _attach_unified_v20_critic_hook(critic, optimizer.record)
        elif formulation == "unified_v21":
            from .._unified_v21 import (
                _UnifiedV21ObserverStepRecord,
                _attach_unified_v21_critic_hook,
                collect_conv_layouts,
                collect_scalar_geometries,
            )
            optimizer.record = _UnifiedV21ObserverStepRecord()
            optimizer._unified_v21_record = optimizer.record
            optimizer._unified_v11_record = optimizer.record
            optimizer._unified_record = optimizer.record
            optimizer._t1c_record = optimizer.record
            optimizer._t2_record = optimizer.record
            if hasattr(optimizer, "_conv_layouts"):
                optimizer._conv_layouts.update(collect_conv_layouts((critic,)))
            if hasattr(optimizer, "_scalar_geometries"):
                optimizer._scalar_geometries.update(collect_scalar_geometries((critic,)))
            _attach_unified_v21_critic_hook(critic, optimizer.record)
        elif formulation == "unified_v22":
            from .._unified_v22 import (
                _UnifiedV22ObserverStepRecord,
                _attach_unified_v22_critic_hook,
                collect_conv_layouts,
                collect_scalar_geometries,
            )
            optimizer.record = _UnifiedV22ObserverStepRecord()
            optimizer._unified_v22_record = optimizer.record
            optimizer._unified_v11_record = optimizer.record
            optimizer._unified_record = optimizer.record
            optimizer._t1c_record = optimizer.record
            optimizer._t2_record = optimizer.record
            if hasattr(optimizer, "_conv_layouts"):
                optimizer._conv_layouts.update(collect_conv_layouts((critic,)))
            if hasattr(optimizer, "_scalar_geometries"):
                optimizer._scalar_geometries.update(collect_scalar_geometries((critic,)))
            _attach_unified_v22_critic_hook(critic, optimizer.record)
        elif formulation == "axiom":
            from .._axiom.state import AxiomStepRecord, _attach_axiom_critic_hook
            optimizer.record = AxiomStepRecord()
            optimizer._axiom_record = optimizer.record
            if hasattr(optimizer, "bind_module_layouts"):
                optimizer.bind_module_layouts((critic,))
            _attach_axiom_critic_hook(critic, optimizer.record)
        elif formulation == "axiom_v7":
            from .._axiom_v7.state import AxiomV7StepRecord, _attach_axiom_v7_critic_hook
            optimizer.record = AxiomV7StepRecord()
            optimizer._axiom_v7_record = optimizer.record
            if hasattr(optimizer, "bind_module_layouts"):
                optimizer.bind_module_layouts((critic,))
            _attach_axiom_v7_critic_hook(critic, optimizer.record)
        elif formulation == "wfr_core":
            from .._wfr_core.state import WFRCoreState, attach_wfr_critic_hook
            optimizer.record = WFRCoreState()
            optimizer._wfr_record = optimizer.record
            if hasattr(optimizer, "bind_module_layouts"):
                optimizer.bind_module_layouts((critic,))
            attach_wfr_critic_hook(critic, optimizer.record)
        elif formulation == "cond_fiber":
            from ..cond_fiber import _CondFiberObserverStepRecord, _attach_cond_fiber_critic_hook
            optimizer.record = _CondFiberObserverStepRecord()
            optimizer._unified_record = optimizer.record
            optimizer._t1c_record = optimizer.record
            optimizer._t2_record = optimizer.record
            optimizer._cond_fiber_record = optimizer.record
            _attach_cond_fiber_critic_hook(critic, optimizer.record)
        elif formulation == "t1_coupling":
            from ..t1_coupling import _T1CouplingObserverStepRecord, _attach_t1_coupling_critic_hook
            optimizer.record = _T1CouplingObserverStepRecord()
            optimizer._t1c_record = optimizer.record
            _attach_t1_coupling_critic_hook(critic, optimizer.record)
        elif formulation == "rgdt":
            from ..t3_dynamics import _RGDTObserverStepRecord, _attach_rgdt_critic_hook
            optimizer.record = _RGDTObserverStepRecord()
            optimizer._rgdt_record = optimizer.record
            _attach_rgdt_critic_hook(critic, optimizer.record)
        elif formulation == "t4_nash":
            from ..t4_nash import _T4NashObserverStepRecord, _attach_t4_critic_hook
            optimizer.record = _T4NashObserverStepRecord()
            optimizer._t4_record = optimizer.record
            _attach_t4_critic_hook(critic, optimizer.record)
        elif formulation == "t4_nash_v3":
            from ..nash_v3 import _NashV3ObserverStepRecord, _attach_nash_v3_critic_hook
            optimizer.record = _NashV3ObserverStepRecord()
            optimizer._nash_v3_record = optimizer.record
            optimizer._t4_record = optimizer.record
            _attach_nash_v3_critic_hook(critic, optimizer.record)
        elif formulation == "minimal":
            from ..minimal import MinimalStepRecord, _attach_minimal_critic_hook
            optimizer.record = MinimalStepRecord()
            optimizer._minimal_record = optimizer.record
            _attach_minimal_critic_hook(critic, optimizer.record)
        elif recipe.rhbi_weight > 0 or recipe.rhbi_critic_weight > 0:
            from ..rhbi import _RHBIObserverStepRecord, _attach_rhbi_critic_hook
            optimizer.record = _RHBIObserverStepRecord()
            optimizer._rhbi_record = optimizer.record
            _attach_rhbi_critic_hook(critic, optimizer.record)
        elif getattr(recipe, "t1c_weight", 0.0) > 0:
            from ..t1_coupling import _T1CouplingObserverStepRecord, _attach_t1_coupling_critic_hook
            optimizer.record = _T1CouplingObserverStepRecord()
            optimizer._t1c_record = optimizer.record
            _attach_t1_coupling_critic_hook(critic, optimizer.record)
        else:
            optimizer.record = CriticStepRecord()
    return optimizer
