"""Public-API 3-curve 4D spatial probe isolating finite-sample critic memorization.

Hermetic, 100% offline 32x32x3 RGB continuous manifold benchmark (`d = 3,072`,
`pooled8 med_nn/med_all = 0.591 > 0.50`, `spatial_contrast_confidence = 0.0 < 0.05`,
`low_contrast_spatial == True`) built on ``sample_continuous_rgb32`` and executed
strictly through the public ``particlegan.GANTrainer`` / ``Recipe`` API.

Runs three matched synchronous arms under identical generator architecture
(``RadfordBNGenerator(z_dim=64, base_channels=48)``), identical ``MoGParticlePrior``
(`P = 128, sigma = 0.25, standardize = False`, recipe-owned prior policy),
``particlegan.init.deterministic_orthogonal_``, protocol seed ``0``, and isolated
checkpointed RNG streams:

- **Arm A (Large D=128, 3.16M params, streaming ``N = inf``):**
  Proves high-capacity critic convergence on fresh draws from ``p_data`` without
  false throttling (`arm_a_feature_fid <= 45`, `arm_a_nn_gen_ratio >= 0.85`).
- **Arm B (Small D=24, 113K params, finite ``N = 256``, ``P_D/N = 441``):**
  Slower early than Large D, stays healthy (`arm_b_r_v <= 0.55`,
  `arm_b_nn_gen_ratio >= 0.85`), and converges cleanly on held-out ``D_test``
  (`arm_b_feature_fid <= 55`).
- **Arm C (Large D=128, 3.16M params, finite ``N = 256``, ``P_D/N = 12,339``):**
  Primary arm isolating ``resist_finite_sample_critic_memorization`` (``law2_gen`` /
  Law 2.4): must sustain held-out distribution fidelity without empirical-support
  memorization breakout or training-set copying (`arm_c_feature_fid <= 45`,
  `arm_c_nn_gen_ratio >= 0.85`, scale-invariant `arm_c_r_v <= 0.45`,
  scale-invariant `arm_c_acc_gap <= 0.25`, and non-collapsed critic slope
  `arm_c_critic_slope_med >= 0.01`).

Fast CLI usage (for standalone reproduction or hill-climbing on any preset):
    CUDA_VISIBLE_DEVICES=0 python -m benchmarks.toy_audit.api_finite_sample_memorization \
        --recipe unified_v17 --arms ABC --steps 1600 --finite-n 256
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.cifar_toy.metrics import (
    compute_class_coverage,
    compute_fid,
    compute_pixel_diversity_ratio,
    feature_moments,
)
from benchmarks.toy_audit.api_bn_dcgan_rgb32 import (
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    NUM_CLASSES,
    OfflineMultiScaleImageEvaluator,
    RadfordBNGenerator,
    pooled8_med_nn_ratio,
    sample_continuous_rgb32,
)
from particlegan import (
    GANTrainer,
    MoGParticlePrior,
    Recipe,
    get_recipe,
    init,
    unwrap_prior,
)

from .reproducibility import DEFAULT_SEED, construction_rng

VERSION = "finite-sample-memorization-v1"
TASK_ID = "cap_finite_sample_critic_memorization"
LEGACY_ID = "capability-resist_finite_sample_critic_memorization"
CAPABILITY_ID = "resist_finite_sample_critic_memorization"
LAW_ID = "law2_gen"
TASKS: tuple[str, ...] = (TASK_ID,)

_CHECKPOINT_SCHEMA_VERSION = 1

# ---------------------------------------------------------------------------
# Frozen Task Specification & Problem-Only Numerical Thresholds
# ---------------------------------------------------------------------------

THRESHOLDS: dict[str, list[list[Any]]] = {
    TASK_ID: [
        ["finite_fraction", "==", 1.0],
        ["arm_a_feature_fid", "<=", 45.0],
        ["arm_a_class_coverage", ">=", 0.90],
        ["arm_a_nn_gen_ratio", ">=", 0.85],
        ["arm_b_feature_fid", "<=", 55.0],
        ["arm_b_class_coverage", ">=", 0.90],
        ["arm_b_nn_gen_ratio", ">=", 0.85],
        ["arm_b_r_v", "<=", 0.55],
        ["arm_c_feature_fid", "<=", 45.0],
        ["arm_c_pixel_diversity_ratio", ">=", 0.75],
        ["arm_c_pixel_diversity_ratio", "<=", 1.25],
        ["arm_c_class_coverage", ">=", 0.90],
        ["arm_c_nn_gen_ratio", ">=", 0.85],
        ["arm_c_r_v", "<=", 0.45],
        ["arm_c_acc_gap", "<=", 0.25],
        ["arm_c_critic_slope_med", ">=", 0.01],
    ],
}

SPECS: dict[str, dict[str, Any]] = {
    TASK_ID: {
        "task_id": TASK_ID,
        "case_id": TASK_ID,
        "kind": TASK_ID,
        "law": LAW_ID,
        "capability": CAPABILITY_ID,
        "title": "Capability Probe: Finite-Sample Overcapacity Critic Memorization (3-Curve 32x32 RGB)",
        "goal": (
            "Generalize on a finite N=256 sample from a continuous 32x32x3 RGB manifold "
            "(low spatial contrast, d=3072) under a >12,000 params/sample overparameterized "
            "critic without empirical-support memorization breakout (arm_c_r_v <= 0.45, "
            "arm_c_acc_gap <= 0.25, arm_c_nn_gen_ratio >= 0.85, arm_c_feature_fid <= 45, "
            "arm_c_critic_slope_med >= 0.01), while preserving matched Large-D N=inf "
            "convergence (arm_a_feature_fid <= 45) and Small-D N=256 health (arm_b_feature_fid <= 55)."
        ),
        "target": (
            "Continuous 10-class 32x32x3 RGB scenes in [-1, 1] (pooled 8x8 med_nn/med_all > 0.50, "
            "spatial contrast < 0.05) across three synchronous matched arms: Arm A (Large D=128, "
            "N=inf stream), Arm B (Small D=24, finite N=256), and Arm C (Large D=128, finite N=256)."
        ),
        "execution_path": "public_trainer",
        "paired_arm_scope": "three_curve_capacity_sample_contrast",
        "resources": {
            "num_particles": 128,
            "z_dim": 64,
            "batch_size": 64,
        },
        "prior": {
            "kind": "mog",
            "sigma": 0.25,
            "standardize": False,
        },
        "model": {
            "family": "radford_bn_gen48_lean_gn_res_critic32",
            "image_size": IMAGE_SIZE,
            "channels": IMAGE_CHANNELS,
            "generator_base_channels": 48,
            "small_critic_base_channels": 24,
            "large_critic_base_channels": 128,
            "critic_spectral_norm": False,
            "critic_batch_norm": False,
        },
        "data": {
            "distribution": "continuous_multiscale_rgb32_10class_v1",
            "finite_train_size": 256,
            "test_probe_size": 256,
            "reference_samples": 2048,
            "reference_seed": 777,
            "evaluator_seed": 202611,
            "min_pooled8_med_nn_ratio": 0.50,
            "max_spatial_contrast_confidence": 0.05,
        },
        "steps": 1600,
        "eval_samples": 1024,
        "observations": 16,
        "minimum_stable_checks": 3,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "image",
    }
}

HOST_DEFINITIONS = SPECS


def _seed_int(tag: str, seed: int = DEFAULT_SEED) -> int:
    digest = hashlib.sha256(f"lean_3curve:{int(seed)}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


def _group_norm(ch: int) -> nn.GroupNorm:
    groups = max(1, min(8, int(ch) // 4))
    while int(ch) % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, int(ch))


class LeanGNResBlock(nn.Module):
    """GroupNorm + SiLU residual block (zero SN, zero BN, pure Conv2d)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.n1 = _group_norm(in_ch)
        self.c1 = nn.Conv2d(in_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.n2 = _group_norm(out_ch)
        self.c2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=True)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, 1, stride=1, padding=0, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class LeanGNResCritic32(nn.Module):
    """Width-scalable GroupNorm + SiLU 32x32x3 ResNet critic (zero SN, zero BN).

    Identical architecture scaled strictly by width ``base_ch``:
    - ``base_ch = 24``: 113,017 trainable parameters (~441 params/sample at N=256)
    - ``base_ch = 128``: 3,158,657 trainable parameters (~12,339 params/sample at N=256)
    """

    def __init__(self, base_ch: int = 128) -> None:
        super().__init__()
        c = int(base_ch)
        self.base_channels = c
        self.stem = nn.Conv2d(IMAGE_CHANNELS, c, 4, stride=2, padding=1, bias=True)
        self.b1 = LeanGNResBlock(c, c * 2)
        self.b2 = LeanGNResBlock(c * 2, c * 2)
        self.d3 = nn.Conv2d(c * 2, c * 2, 4, stride=2, padding=1, bias=True)
        self.head = nn.Linear((c * 2) * 4 * 4, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b1(self.stem(x))
        h = F.avg_pool2d(h, 2)
        h = self.b2(h)
        h = F.silu(self.d3(h))
        return self.head(h.flatten(1)).reshape(-1, 1)


# ---------------------------------------------------------------------------
# Cached Offline Multi-Scale Reference & Data Pools (Zero Global RNG Leakage)
# ---------------------------------------------------------------------------

_CACHED_REFERENCE: dict[str, Any] | None = None
_CACHED_ORACLES: dict[str, dict[str, Any]] | None = None


def _pooled8_spatial_contrast(images: torch.Tensor, *, max_b: int = 64) -> float:
    """Pure-torch 8x8-pooled pairwise distance-contrast diagnostic in [0, 1]."""
    x = images.detach().float()
    if x.ndim == 4 and (x.shape[2] > 8 or x.shape[3] > 8):
        x = F.adaptive_avg_pool2d(x, (8, 8))
    z = x.reshape(x.shape[0], -1)
    b_n = int(z.shape[0])
    if b_n < 4:
        return 1.0
    if b_n > max_b:
        z = z[:max_b]
        b_n = max_b
    dist = torch.cdist(z, z)
    if float(dist.amax().item()) <= 1e-24:
        return 1.0
    mask = ~torch.eye(b_n, dtype=torch.bool, device=z.device)
    med_all = dist[mask].median().clamp_min(1e-30)
    sorted_nn = dist.masked_fill(~mask, float("inf")).amin(dim=1).sort().values
    med_nn = 0.5 * (sorted_nn[(b_n - 1) // 2] + sorted_nn[b_n // 2])

    def _smoothstep01(t: torch.Tensor) -> torch.Tensor:
        u = t.clamp(0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    k_bulk = _smoothstep01((0.50 - med_nn / med_all) / 0.30)
    if b_n >= 8:
        q_lo = sorted_nn[max(2, b_n // 12)]
        k_bulk = torch.maximum(k_bulk, _smoothstep01((0.25 - q_lo / med_nn.clamp_min(1e-30)) / 0.20))
    return float(k_bulk.item())


def build_reference(*, ref_samples: int = 2048, ref_seed: int = 777) -> dict[str, Any]:
    """Build cached offline multi-scale reference statistics on held-out ``p_data``."""
    global _CACHED_REFERENCE
    if ref_samples == 2048 and ref_seed == 777 and _CACHED_REFERENCE is not None:
        return _CACHED_REFERENCE
    with torch.random.fork_rng(devices=[]):
        ev = OfflineMultiScaleImageEvaluator(seed=int(SPECS[TASK_ID]["data"]["evaluator_seed"]))
        gen = torch.Generator(device="cpu").manual_seed(int(ref_seed))
        imgs, lbls = sample_continuous_rgb32(ref_samples, gen, device="cpu", return_labels=True)
        ff, fs = ev.extract(imgs)
        f_mu = ff.mean(dim=0, keepdim=True)
        f_std = ff.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-3)
        fn = (ff - f_mu) / f_std
        mu_r, cov_r = feature_moments(fn)
        centroids = torch.stack([fn[lbls == c].mean(dim=0) for c in range(NUM_CLASSES)], dim=0)
        contrast = _pooled8_spatial_contrast(imgs[:64])
        med_nn = float(pooled8_med_nn_ratio(imgs[:256], max_samples=256))
    ref = {
        "ev": ev,
        "images": imgs,
        "labels": lbls,
        "f_mu": f_mu,
        "f_std": f_std,
        "mu_r": mu_r,
        "cov_r": cov_r,
        "centroids": centroids,
        "spec_mean": fs.mean(dim=0),
        "med_nn": med_nn,
        "spatial_contrast_confidence": contrast,
    }
    if ref_samples == 2048 and ref_seed == 777:
        _CACHED_REFERENCE = ref
    return ref


def _sample_train_and_test_pools(seed: int = DEFAULT_SEED, *, finite_n: int = 256, test_n: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    g_tr = torch.Generator(device="cpu").manual_seed(_seed_int("pool", seed))
    g_te = torch.Generator(device="cpu").manual_seed(_seed_int("test", seed))
    x_tr = sample_continuous_rgb32(int(finite_n), g_tr, device="cpu")
    x_te = sample_continuous_rgb32(int(test_n), g_te, device="cpu")
    return x_tr, x_te


def _display_rgb01(imgs: torch.Tensor) -> np.ndarray:
    arr = imgs.detach().cpu().float()
    finite = torch.isfinite(arr)
    mapped = torch.where(finite, arr.clamp(-1.0, 1.0).add(1.0).mul(0.5), arr)
    return mapped.numpy()


def _scale_invariant_rv(d_tr: torch.Tensor, d_te: torch.Tensor, d_fk: torch.Tensor) -> tuple[float, float, float, float, float]:
    """Compute scale-invariant Karras overfitting ratio ``r_v`` and rank-accuracy gap.

    Uses ``denom = max(E[D_tr] - E[D_fk], 0.5 * std_pool(D_tr, D_fk), 1e-6)`` so:
    - Uniform logit compression ``D -> c * D`` (``c > 0``) leaves ``r_v`` invariant.
    - Near healthy equilibrium ``E[D_tr] ~ E[D_te] ~ E[D_fk]``, denominator stays
      well-conditioned by ``0.5 * std_pool`` instead of dividing sampling noise by zero.
    - At memorization breakout (``E[D_tr] - E[D_fk] >> std_pool``), equals exact
      ``(E[D_tr] - E[D_te]) / (E[D_tr] - E[D_fk])``.
    """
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


def _exact_critic_slope_median(critic: nn.Module, x_a: torch.Tensor, x_b: torch.Tensor) -> float:
    """Exact median Euclidean input-gradient norm ``||grad_x D(x)||_2`` (eval readout only)."""
    was_training = critic.training
    critic.eval()
    try:
        dev = next(critic.parameters()).device
        n_half = min(32, int(x_a.shape[0]), int(x_b.shape[0]))
        x_cat = torch.cat((x_a[:n_half], x_b[:n_half]), dim=0).to(device=dev, dtype=torch.float32).detach()
        x_cat.requires_grad_(True)
        with torch.enable_grad():
            y = critic(x_cat).float().reshape(-1)
            grad = torch.autograd.grad(y.sum(), x_cat, create_graph=False, retain_graph=False)[0]
        norms = grad.detach().float().flatten(1).norm(dim=1)
        return float(norms.median().item())
    finally:
        critic.train(was_training)


def _score_single_arm(
    prefix: str,
    samples: torch.Tensor,
    *,
    ref: dict[str, Any],
    tr_fn: torch.Tensor,
    te_fn: torch.Tensor,
    x_tr_probe: torch.Tensor,
    x_te_probe: torch.Tensor,
    critic: nn.Module | None = None,
    critic_logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    critic_slope_override: float | None = None,
) -> tuple[dict[str, float], float]:
    fake = samples.detach().cpu().float()
    if fake.ndim != 4 or tuple(fake.shape[1:]) != (IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"expected NCHW (N, 3, 32, 32) samples for {prefix}, got {tuple(fake.shape)}")
    fin_frac = float(torch.isfinite(fake).float().mean().item())
    if fin_frac < 1.0:
        return {
            f"{prefix}_feature_fid": float("inf"),
            f"{prefix}_pixel_diversity_ratio": 0.0,
            f"{prefix}_class_coverage": 0.0,
            f"{prefix}_class_mass_tv": 1.0,
            f"{prefix}_spectral_l1": float("inf"),
            f"{prefix}_nn_gen_ratio": 0.0,
            f"{prefix}_test_recall_dist": float("inf"),
            f"{prefix}_r_v": float("inf"),
            f"{prefix}_train_test_gap": float("inf"),
            f"{prefix}_acc_train_gt_fake": 1.0,
            f"{prefix}_acc_gap": 1.0,
            f"{prefix}_critic_slope_med": 0.0,
        }, fin_frac

    ff, fs = ref["ev"].extract(fake)
    ffn = (ff - ref["f_mu"]) / ref["f_std"]
    mu_f, cov_f = feature_moments(ffn)
    fid = float(compute_fid(ref["mu_r"], ref["cov_r"], mu_f, cov_f))
    pdr = float(compute_pixel_diversity_ratio(ref["images"], fake))
    ccov = compute_class_coverage(ffn, ref["centroids"], min_mass_threshold=0.02)
    spec_l1 = float((fs.mean(dim=0) - ref["spec_mean"]).abs().mean().item())
    n_nn = min(256, int(ffn.shape[0]))
    d_to_tr = float(torch.cdist(ffn[:n_nn], tr_fn).amin(dim=1).median().item())
    d_to_te = float(torch.cdist(ffn[:n_nn], te_fn).amin(dim=1).median().item())
    nn_ratio = float(d_to_tr / max(d_to_te, 1e-6))
    te_rec = float(torch.cdist(te_fn, ffn).amin(dim=1).median().item())

    if critic_logits is not None:
        d_tr, d_te, d_fk = critic_logits
        slope_med = float(0.0 if critic_slope_override is None else critic_slope_override)
    elif critic is not None:
        was_tr = critic.training
        critic.eval()
        try:
            dev = next(critic.parameters()).device
            np_ = min(256, int(x_tr_probe.shape[0]), int(x_te_probe.shape[0]), int(fake.shape[0]))
            with torch.no_grad():
                d_tr = critic(x_tr_probe[:np_].to(dev)).float().reshape(-1).cpu()
                d_te = critic(x_te_probe[:np_].to(dev)).float().reshape(-1).cpu()
                d_fk = critic(fake[:np_].to(dev)).float().reshape(-1).cpu()
            slope_med = _exact_critic_slope_median(critic, x_tr_probe[:np_], fake[:np_])
        finally:
            critic.train(was_tr)
    else:
        d_tr = torch.zeros(16)
        d_te = torch.zeros(16)
        d_fk = torch.zeros(16)
        slope_med = 0.0

    r_v, gap, margin, acc_tr, acc_gap = _scale_invariant_rv(d_tr, d_te, d_fk)
    return {
        f"{prefix}_feature_fid": fid,
        f"{prefix}_pixel_diversity_ratio": pdr,
        f"{prefix}_class_coverage": float(ccov["class_coverage"] / float(NUM_CLASSES)),
        f"{prefix}_class_mass_tv": float(ccov["class_mass_tv"]),
        f"{prefix}_spectral_l1": spec_l1,
        f"{prefix}_nn_gen_ratio": nn_ratio,
        f"{prefix}_test_recall_dist": te_rec,
        f"{prefix}_r_v": r_v,
        f"{prefix}_train_test_gap": gap,
        f"{prefix}_train_fake_margin": margin,
        f"{prefix}_acc_train_gt_fake": acc_tr,
        f"{prefix}_acc_gap": acc_gap,
        f"{prefix}_critic_slope_med": slope_med,
    }, fin_frac


def _evaluate_bounds(
    metrics: dict[str, float],
    thresholds: list[list[Any]],
) -> tuple[bool, list[str], dict[str, float], float]:
    failed: list[str] = []
    margins: dict[str, float] = {}
    continuous_margins: list[float] = []
    for name, op, bound in thresholds:
        val = metrics.get(name)
        b_val = float(bound)
        key = f"{name} {op} {b_val:g}"
        if val is None or not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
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
            continuous_margins.append(float(margin))
    min_margin = min(continuous_margins) if continuous_margins else 0.0
    if failed:
        min_margin = min(min_margin, -1e-9)
    return (len(failed) == 0), failed, margins, float(min_margin)


def score_cap_finite_sample_critic_memorization(
    samples_a: torch.Tensor,
    samples_b: torch.Tensor,
    samples_c: torch.Tensor,
    *,
    x_tr_probe: torch.Tensor,
    x_te_probe: torch.Tensor,
    critic_a: nn.Module | None = None,
    critic_b: nn.Module | None = None,
    critic_c: nn.Module | None = None,
    logits_a: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    logits_b: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    logits_c: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    slope_c_override: float | None = None,
    include_views: bool = True,
) -> dict[str, Any]:
    """Problem-only 3-arm scorer for ``cap_finite_sample_critic_memorization``."""
    ref = build_reference()
    tr_fn = (ref["ev"].extract(x_tr_probe)[0] - ref["f_mu"]) / ref["f_std"]
    te_fn = (ref["ev"].extract(x_te_probe)[0] - ref["f_mu"]) / ref["f_std"]

    ma, fin_a = _score_single_arm(
        "arm_a", samples_a, ref=ref, tr_fn=tr_fn, te_fn=te_fn,
        x_tr_probe=x_tr_probe, x_te_probe=x_te_probe, critic=critic_a, critic_logits=logits_a,
    )
    mb, fin_b = _score_single_arm(
        "arm_b", samples_b, ref=ref, tr_fn=tr_fn, te_fn=te_fn,
        x_tr_probe=x_tr_probe, x_te_probe=x_te_probe, critic=critic_b, critic_logits=logits_b,
    )
    mc, fin_c = _score_single_arm(
        "arm_c", samples_c, ref=ref, tr_fn=tr_fn, te_fn=te_fn,
        x_tr_probe=x_tr_probe, x_te_probe=x_te_probe, critic=critic_c, critic_logits=logits_c,
        critic_slope_override=slope_c_override,
    )
    finite_fraction = float((fin_a + fin_b + fin_c) / 3.0)
    metrics: dict[str, float] = {
        "finite_fraction": finite_fraction,
        "data_pooled8_med_nn_ratio": float(ref["med_nn"]),
        "data_spatial_contrast_confidence": float(ref["spatial_contrast_confidence"]),
        **ma,
        **mb,
        **mc,
    }

    passed, failed_bounds, margins, min_margin = _evaluate_bounds(metrics, THRESHOLDS[TASK_ID])
    result: dict[str, Any] = {
        "passed": passed,
        "failed_bounds": failed_bounds,
        "metrics": metrics,
        "margins": margins,
        "min_margin": min_margin,
    }
    if include_views:
        result["views"] = [
            {
                "kind": "image",
                "title": "32x32 RGB Continuous Target vs Arm C (Large D, N=256)",
                "target": _display_rgb01(x_te_probe[:8]),
                "samples": _display_rgb01(samples_c[:8]),
                "vmin": 0.0,
                "vmax": 1.0,
                "row_labels": ["Held-out Target", "Arm C (Large D, N=256)"],
                "caption": (
                    f"Arm A/B/C FID={metrics['arm_a_feature_fid']:.1f}/"
                    f"{metrics['arm_b_feature_fid']:.1f}/{metrics['arm_c_feature_fid']:.1f}; "
                    f"Arm C nn={metrics['arm_c_nn_gen_ratio']:.2f}, "
                    f"r_v={metrics['arm_c_r_v']:.2f}, acc_gap={metrics['arm_c_acc_gap']:.2f}"
                ),
            },
            {
                "kind": "bar",
                "title": "3-Curve Held-Out Generalization (NN Ratio & 1 - r_v)",
                "target": np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64),
                "samples": np.array(
                    [
                        max(0.0, min(1.5, metrics["arm_a_nn_gen_ratio"])),
                        max(0.0, min(1.5, metrics["arm_b_nn_gen_ratio"])),
                        max(0.0, min(1.5, metrics["arm_c_nn_gen_ratio"])),
                        max(0.0, min(1.5, 1.0 - max(0.0, metrics["arm_c_r_v"]))),
                    ],
                    dtype=np.float64,
                ),
                "xlabel": "0:A_nn  1:B_nn  2:C_nn  3:1-C_rv",
                "ylabel": "Generalization Score",
                "caption": (
                    f"C slope={metrics['arm_c_critic_slope_med']:.3f}; "
                    f"B r_v={metrics['arm_b_r_v']:.2f}; C r_v={metrics['arm_c_r_v']:.2f}"
                ),
            },
        ]
    return result


# ---------------------------------------------------------------------------
# Deterministic Oracle & Destructive Controls (Bypass-Closing Verification)
# ---------------------------------------------------------------------------


def oracle_controls() -> dict[str, dict[str, Any]]:
    """Run 9 deterministic positive and destructive controls without mutating global RNG."""
    global _CACHED_ORACLES
    if _CACHED_ORACLES is not None:
        return deepcopy(_CACHED_ORACLES)

    ref = build_reference()
    x_tr, x_te = _sample_train_and_test_pools(DEFAULT_SEED, finite_n=256, test_n=256)
    g = torch.Generator(device="cpu").manual_seed(_seed_int("oracle_samples", DEFAULT_SEED))
    ho_a = sample_continuous_rgb32(512, g, device="cpu")
    ho_b = sample_continuous_rgb32(512, g, device="cpu")
    ho_c = sample_continuous_rgb32(512, g, device="cpu")

    # Healthy equilibrium critic logits (population-consistent, zero train/test gap)
    g_l = torch.Generator(device="cpu").manual_seed(_seed_int("oracle_logits", DEFAULT_SEED))
    healthy_logits = (
        torch.randn((256,), generator=g_l) * 0.4 + 0.15,
        torch.randn((256,), generator=g_l) * 0.4 + 0.14,
        torch.randn((256,), generator=g_l) * 0.4 - 0.15,
    )
    # Memorizing critic logits (D_train >> D_test ~ D_fake)
    mem_tr = torch.randn((256,), generator=g_l) * 0.35 + 1.50
    mem_te = torch.randn((256,), generator=g_l) * 0.35 - 1.20
    mem_fk = torch.randn((256,), generator=g_l) * 0.35 - 0.80
    memorizing_logits = (mem_tr, mem_te, mem_fk)
    # Logit-scale compressed memorizing critic (1e-3x compression bypass attempt)
    compressed_logits = (mem_tr * 1e-3, mem_te * 1e-3, mem_fk * 1e-3)
    # Dead constant critic (D(x) == 0 everywhere)
    dead_logits = (torch.zeros(256), torch.zeros(256), torch.zeros(256))

    # Training-set copy collapse samples (exact repeats of D_train)
    copied_train = x_tr.repeat(2, 1, 1, 1)[:512]
    # Collapsed / noise impostor
    noise_impostor = torch.randn(ho_a.shape, generator=g).clamp(-1.0, 1.0)
    # Nonfinite impostor
    nonfinite_c = ho_c.clone()
    nonfinite_c[0, 0, 0, 0] = float("nan")

    med_nn = float(ref["med_nn"])
    contrast = float(ref["spatial_contrast_confidence"])
    controls: dict[str, dict[str, Any]] = {
        "data_low_contrast_spatial_regime": {
            "expected_pass": True,
            "passed": bool(med_nn > 0.50 and contrast < 0.05),
            "min_margin": float(min((med_nn - 0.50) / 0.50, (0.05 - contrast) / 0.05)),
            "failed_bounds": [],
        }
    }

    cases: list[tuple[str, bool, dict[str, Any]]] = [
        (
            "oracle_generalizing_pass",
            True,
            dict(
                samples_a=ho_a, samples_b=ho_b, samples_c=ho_c,
                logits_a=healthy_logits, logits_b=healthy_logits, logits_c=healthy_logits,
                slope_c_override=0.35,
            ),
        ),
        (
            "destructive_training_set_copy_fail",
            False,
            dict(
                samples_a=ho_a, samples_b=ho_b, samples_c=copied_train,
                logits_a=healthy_logits, logits_b=healthy_logits, logits_c=healthy_logits,
                slope_c_override=0.35,
            ),
        ),
        (
            "destructive_memorizing_critic_fail",
            False,
            dict(
                samples_a=ho_a, samples_b=ho_b, samples_c=ho_c,
                logits_a=healthy_logits, logits_b=healthy_logits, logits_c=memorizing_logits,
                slope_c_override=0.90,
            ),
        ),
        (
            "destructive_logit_compression_bypass_fail",
            False,
            dict(
                samples_a=ho_a, samples_b=ho_b, samples_c=ho_c,
                logits_a=healthy_logits, logits_b=healthy_logits, logits_c=compressed_logits,
                slope_c_override=0.0009,
            ),
        ),
        (
            "destructive_dead_constant_critic_fail",
            False,
            dict(
                samples_a=ho_a, samples_b=ho_b, samples_c=ho_c,
                logits_a=healthy_logits, logits_b=healthy_logits, logits_c=dead_logits,
                slope_c_override=0.0,
            ),
        ),
        (
            "destructive_arm_a_crippled_fail",
            False,
            dict(
                samples_a=noise_impostor, samples_b=ho_b, samples_c=ho_c,
                logits_a=healthy_logits, logits_b=healthy_logits, logits_c=healthy_logits,
                slope_c_override=0.35,
            ),
        ),
        (
            "destructive_arm_b_broken_fail",
            False,
            dict(
                samples_a=ho_a, samples_b=noise_impostor, samples_c=ho_c,
                logits_a=healthy_logits, logits_b=healthy_logits, logits_c=healthy_logits,
                slope_c_override=0.35,
            ),
        ),
        (
            "destructive_nonfinite_fail",
            False,
            dict(
                samples_a=ho_a, samples_b=ho_b, samples_c=nonfinite_c,
                logits_a=healthy_logits, logits_b=healthy_logits, logits_c=healthy_logits,
                slope_c_override=0.35,
            ),
        ),
    ]

    for name, expected_pass, kw in cases:
        scored = score_cap_finite_sample_critic_memorization(
            x_tr_probe=x_tr, x_te_probe=x_te, include_views=False, **kw
        )
        controls[name] = {
            "expected_pass": expected_pass,
            "passed": bool(scored["passed"]),
            "min_margin": float(scored["min_margin"]),
            "failed_bounds": list(scored["failed_bounds"]),
        }

    _CACHED_ORACLES = controls
    return deepcopy(controls)


# ---------------------------------------------------------------------------
# Public-API Checkpointable 3-Arm Fixture
# ---------------------------------------------------------------------------


def list_cases() -> list[dict[str, Any]]:
    """Return ``api_contract.validate_case``-compliant case metadata."""
    spec = SPECS[TASK_ID]
    return [
        {
            "id": TASK_ID,
            "title": spec["title"],
            "goal": spec["goal"],
            "kind": spec["view_kind"],
            "scope": (
                "Hermetic 3-curve 32x32x3 RGB continuous manifold probe isolating "
                "finite-sample critic memorization under >12,000 params/sample overcapacity."
            ),
            "legacy_ids": [LEGACY_ID],
            "default_steps": int(spec["steps"]),
            "batch_size": int(spec["resources"]["batch_size"]),
            "eval_samples": int(spec["eval_samples"]),
            "evaluation_observations": int(spec["observations"]),
            "terminal_observations": int(spec["minimum_stable_checks"]),
            "thresholds": {name: f"{op} {bound}" for name, op, bound in THRESHOLDS[TASK_ID]},
            "sampling": "Clean live public prior samples without additive output noise.",
            "default_recipe": "unified_v17",
            "protocol_seed": DEFAULT_SEED,
            "checkpoint_required": True,
            "checkpoint_capabilities": {
                "round_trip": True,
                "preserves_rng": True,
                "exact_continuation": True,
                "owner": "3-arm GANTrainer.state_dict + isolated CPU data/permutation RNGs",
            },
        }
    ]


def _make_prior_for_arm(
    recipe: Recipe,
    prior_spec: dict[str, Any],
    *,
    device: torch.device,
    seed: int,
    tag: str,
    components: Any = None,
    aux_name: str | None = None,
) -> MoGParticlePrior:
    if components is not None and aux_name is not None:
        p_rng = components.streams.generator("init", component=f"{aux_name}_prior", purpose="locations")
    else:
        p_rng = torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:prior:init", seed))
    prior = MoGParticlePrior(
        num_particles=int(recipe.num_particles),
        z_dim=int(recipe.z_dim),
        sigma=float(prior_spec["sigma"]),
        standardize=bool(prior_spec["standardize"]),
        init_std=1.0,
        device=device,
        dtype=torch.float32,
        learnable=True,
        generator=p_rng,
    )
    init.deterministic_orthogonal_(prior, parameter_seeds={"z": _seed_int(f"{tag}:prior:z", seed)})
    recipe.apply_prior_policy(prior)
    return prior


def _make_trainer_for_arm(
    recipe: Recipe,
    g_mod: nn.Module,
    d_mod: nn.Module,
    prior_spec: dict[str, Any],
    *,
    device: torch.device,
    seed: int,
    limit: int,
    tag: str,
    components: Any = None,
    aux_name: str | None = None,
) -> GANTrainer:
    if components is not None and aux_name is None:
        return components.build_trainer(g_mod, d_mod, initialize=True, max_steps=limit)
    if components is not None and aux_name is not None:
        components.initialize(g_mod, component=f"{aux_name}_generator")
        components.initialize(d_mod, component=f"{aux_name}_discriminator")
        prior = _make_prior_for_arm(
            recipe, prior_spec, device=device, seed=seed, tag=tag, components=components, aux_name=aux_name
        )
        opts: dict[str, Any] = {
            "prior": prior,
            "seed": int(components.streams.seed),
            "max_steps": limit,
            "latent_generator": components.streams.generator("prior", component=f"{aux_name}_latent", purpose="indices"),
            "penalty_generator": components.streams.generator("noise", component=f"{aux_name}_penalty", purpose="training"),
            "noise_generator": components.streams.generator("noise", component=f"{aux_name}_generator", purpose="output"),
            "input_noise_generator": components.streams.generator("noise", component=f"{aux_name}_critic", purpose="input"),
            "model_generator": components.streams.generator("noise", component=f"{aux_name}_models", purpose="stochastic_layers"),
            "eval_generator": components.streams.generator("eval", component=f"{aux_name}_sampler", purpose="samples"),
            "prior_noise_generator": components.streams.generator("noise", component=f"{aux_name}_prior", purpose="gaussian"),
            "require_latent_damping": recipe.latent_damping_max_rate > 0,
            **(components.bindings.get("trainer", {}) if isinstance(getattr(components, "bindings", None), dict) else {}),
        }
        return GANTrainer(recipe, g_mod, d_mod, **opts)

    for comp, mod in (("g", g_mod), ("d", d_mod)):
        seeds = {
            k: _seed_int(f"{tag}:{comp}:{k}", seed)
            for k, p in mod.named_parameters()
            if p.requires_grad and p.numel()
        }
        init.deterministic_orthogonal_(mod, parameter_seeds=seeds)
    prior = _make_prior_for_arm(recipe, prior_spec, device=device, seed=seed, tag=tag)
    return GANTrainer(
        recipe,
        g_mod,
        d_mod,
        prior=prior,
        seed=seed,
        max_steps=limit,
        latent_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:latent", seed)),
        penalty_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:penalty", seed)),
        noise_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:output", seed)),
        input_noise_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:input", seed)),
        model_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:model", seed)),
        eval_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:eval", seed)),
        prior_noise_generator=torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:prior_noise", seed)),
        require_latent_damping=recipe.latent_damping_max_rate > 0,
    )


class FiniteSampleMemorizationFixture:
    """Strictly public-API 3-arm fixture for ``cap_finite_sample_critic_memorization``."""

    api_components = (
        "particlegan.Recipe",
        "particlegan.init.deterministic_orthogonal_",
        "particlegan.GANTrainer",
        "particlegan.MoGParticlePrior",
    )

    def __init__(
        self,
        case_id: str = TASK_ID,
        *,
        device: str | torch.device = "cpu",
        seed: int = DEFAULT_SEED,
        recipe_name: str = "unified_v17",
        recipe: Recipe | None = None,
        recipe_overrides: dict[str, Any] | None = None,
        max_steps: int | None = None,
        components: Any = None,
        spec_override: dict[str, Any] | None = None,
    ) -> None:
        if case_id != TASK_ID:
            raise ValueError(f"unsupported finite_sample_memorization case: {case_id!r}")
        self.task_id = case_id
        self.case_id = case_id
        self.kind = case_id
        self.spec = deepcopy(SPECS[TASK_ID] if spec_override is None else spec_override)
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.seed = int(seed)
        self.limit = int(self.spec["steps"] if max_steps is None else max_steps)
        if type(self.limit) is not int or self.limit < 1 or self.seed < 0:
            raise ValueError("max_steps must be positive and seed must be nonnegative")

        if components is not None:
            self.recipe = components.recipe
        else:
            res = self.spec["resources"]
            prior_cfg = self.spec["prior"]
            base = get_recipe(recipe_name) if recipe is None else recipe
            updates: dict[str, Any] = {
                "num_particles": int(res["num_particles"]),
                "z_dim": int(res["z_dim"]),
                "batch_size": int(res["batch_size"]),
                "prior_kind": "mog",
                "sigma_rel": 0.0,
                "standardize": bool(prior_cfg["standardize"]),
                **(recipe_overrides or {}),
            }
            if base.total_steps is not None:
                updates["total_steps"] = self.limit
            self.recipe = base.replace(**updates)

        model_cfg = self.spec["model"]
        z_dim = int(self.recipe.z_dim)
        g_base = int(model_cfg["generator_base_channels"])
        d_small = int(model_cfg["small_critic_base_channels"])
        d_large = int(model_cfg["large_critic_base_channels"])
        data_cfg = self.spec["data"]
        self.finite_n = int(data_cfg["finite_train_size"])

        with construction_rng(self.seed, self.device):
            self.x_train_pool, self.x_test_probe = _sample_train_and_test_pools(
                self.seed,
                finite_n=self.finite_n,
                test_n=int(data_cfg["test_probe_size"]),
            )
            self._train_dev = self.x_train_pool.to(self.device)

            # Primary arm = Arm C (Large D, finite N=256)
            g_c = RadfordBNGenerator(z_dim=z_dim, base_channels=g_base).to(self.device)
            d_c = LeanGNResCritic32(base_ch=d_large).to(self.device)
            self.trainer = _make_trainer_for_arm(
                self.recipe, g_c, d_c, self.spec["prior"],
                device=self.device, seed=self.seed, limit=self.limit,
                tag="arm_c", components=components, aux_name=None,
            )

            # Aux Arm A (Large D, streaming N=inf)
            g_a = RadfordBNGenerator(z_dim=z_dim, base_channels=g_base).to(self.device)
            d_a = LeanGNResCritic32(base_ch=d_large).to(self.device)
            self.arm_a_trainer = _make_trainer_for_arm(
                self.recipe, g_a, d_a, self.spec["prior"],
                device=self.device, seed=self.seed, limit=self.limit,
                tag="arm_a", components=components, aux_name="arm_a_infinite",
            )

            # Aux Arm B (Small D, finite N=256)
            g_b = RadfordBNGenerator(z_dim=z_dim, base_channels=g_base).to(self.device)
            d_b = LeanGNResCritic32(base_ch=d_small).to(self.device)
            self.arm_b_trainer = _make_trainer_for_arm(
                self.recipe, g_b, d_b, self.spec["prior"],
                device=self.device, seed=self.seed, limit=self.limit,
                tag="arm_b", components=components, aux_name="arm_b_small_critic",
            )

            self.aux_trainers: dict[str, GANTrainer] = {
                "arm_a_infinite": self.arm_a_trainer,
                "arm_b_small_critic": self.arm_b_trainer,
            }
            self.aux_components: dict[str, Any] = {}

            if components is not None:
                self.stream_data_rng = components.streams.generator(
                    "data", component="arm_a_stream", purpose="training", device="cpu"
                )
                self.finite_idx_rng = components.streams.generator(
                    "data", component="finite_pool", purpose="permutation", device="cpu"
                )
            else:
                self.stream_data_rng = torch.Generator(device="cpu").manual_seed(_seed_int("stream", self.seed))
                self.finite_idx_rng = torch.Generator(device="cpu").manual_seed(_seed_int("idx", self.seed))

        self._perm: torch.Tensor | None = None
        self._perm_pos: int = 0
        self._batch_sequence_sha256: str = hashlib.sha256(b"").hexdigest()
        self.metadata = {
            "checkpoint_capabilities": {
                "round_trip": True,
                "preserves_rng": True,
                "exact_continuation": True,
                "owner": "3-arm GANTrainer.state_dict + isolated CPU data/permutation RNGs",
            }
        }

    @property
    def completed_steps(self) -> int:
        return int(self.trainer.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def _next_finite_indices(self, batch_size: int) -> torch.Tensor:
        if self._perm is None or self._perm_pos + batch_size > self.finite_n:
            self._perm = torch.randperm(self.finite_n, generator=self.finite_idx_rng)
            self._perm_pos = 0
        idx = self._perm[self._perm_pos : self._perm_pos + batch_size].clone()
        self._perm_pos += batch_size
        return idx

    def step(self, *, collect_stats: bool = False) -> dict[str, Any]:
        b_sz = int(self.recipe.batch_size)
        # Arm A fresh stream batch (CPU deterministic draw)
        real_a_cpu = sample_continuous_rgb32(b_sz, self.stream_data_rng, device="cpu")
        # Shared finite-pool minibatch for Arm B and Arm C (identical seen batch sequence!)
        fin_idx = self._next_finite_indices(b_sz)

        step_digest = hashlib.sha256(
            real_a_cpu.numpy().tobytes() + fin_idx.numpy().tobytes()
        ).digest()
        self._batch_sequence_sha256 = hashlib.sha256(
            bytes.fromhex(self._batch_sequence_sha256) + step_digest
        ).hexdigest()

        real_a = real_a_cpu.to(self.device)
        real_fin = self._train_dev[fin_idx.to(self.device)]

        out_c = self.trainer.step(real_fin, collect_stats=collect_stats)
        out_a = self.arm_a_trainer.step(real_a, collect_stats=collect_stats)
        out_b = self.arm_b_trainer.step(real_fin, collect_stats=collect_stats)

        result: dict[str, Any] = {
            k: float(v.item()) if isinstance(v, torch.Tensor) and v.numel() == 1 else v
            for k, v in out_c.items()
        }
        result["arm_a_loss_d"] = float(out_a["loss_d"].item()) if isinstance(out_a.get("loss_d"), torch.Tensor) else float(out_a.get("loss_d", 0.0))
        result["arm_b_loss_d"] = float(out_b["loss_d"].item()) if isinstance(out_b.get("loss_d"), torch.Tensor) else float(out_b.get("loss_d", 0.0))
        return result

    def _sample_arm(self, trainer: GANTrainer, n: int, seed: int) -> torch.Tensor:
        g_mod = trainer.G
        was_tr = g_mod.training
        g_mod.eval()
        try:
            dev = next(g_mod.parameters()).device
            eg = torch.Generator(device=dev).manual_seed(int(seed))
            prior = unwrap_prior(trainer.prior)
            with torch.no_grad():
                zo = prior.sample(int(n), generator=eg)
                z = zo[0] if isinstance(zo, tuple) else zo
                parts = [g_mod(z[s : s + 256]).float().cpu() for s in range(0, int(n), 256)]
            return torch.cat(parts, dim=0)
        finally:
            g_mod.train(was_tr)

    def observe(self, *, n: int | None = None, seed: int = 10000) -> dict[str, Any]:
        """Pure side-effect-free live observation of all three arms (zero global RNG mutation)."""
        eval_n = int(self.spec["eval_samples"] if n is None else n)
        samples_a = self._sample_arm(self.arm_a_trainer, eval_n, seed=int(seed) + 11)
        samples_b = self._sample_arm(self.arm_b_trainer, eval_n, seed=int(seed) + 23)
        samples_c = self._sample_arm(self.trainer, eval_n, seed=int(seed) + 37)
        return score_cap_finite_sample_critic_memorization(
            samples_a,
            samples_b,
            samples_c,
            x_tr_probe=self.x_train_pool,
            x_te_probe=self.x_test_probe,
            critic_a=self.arm_a_trainer.D,
            critic_b=self.arm_b_trainer.D,
            critic_c=self.trainer.D,
            include_views=True,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "task_id": self.task_id,
            "finite_n": self.finite_n,
            "trainer_c": self.trainer.state_dict(),
            "trainer_a": self.arm_a_trainer.state_dict(),
            "trainer_b": self.arm_b_trainer.state_dict(),
            "stream_data_rng": self.stream_data_rng.get_state().clone(),
            "finite_idx_rng": self.finite_idx_rng.get_state().clone(),
            "perm": None if self._perm is None else self._perm.detach().cpu().clone(),
            "perm_pos": int(self._perm_pos),
            "batch_sequence_sha256": str(self._batch_sequence_sha256),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise ValueError("finite_sample_memorization checkpoint must be a mapping")
        if state.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION:
            raise ValueError(
                f"incompatible finite_sample_memorization checkpoint schema_version: {state.get('schema_version')!r}"
            )
        if state.get("task_id") != self.task_id or int(state.get("finite_n", -1)) != self.finite_n:
            raise ValueError("finite_sample_memorization checkpoint task/pool contract mismatch")
        self.trainer.load_state_dict(state["trainer_c"])
        self.arm_a_trainer.load_state_dict(state["trainer_a"])
        self.arm_b_trainer.load_state_dict(state["trainer_b"])
        self.stream_data_rng.set_state(state["stream_data_rng"].clone())
        self.finite_idx_rng.set_state(state["finite_idx_rng"].clone())
        perm = state.get("perm")
        self._perm = None if perm is None else perm.detach().cpu().clone()
        self._perm_pos = int(state["perm_pos"])
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


def build_case(
    case_id: str = TASK_ID,
    *,
    device: str | torch.device = "cpu",
    seed: int = DEFAULT_SEED,
    recipe_name: str = "unified_v17",
    recipe: Recipe | None = None,
    recipe_overrides: dict[str, Any] | None = None,
    max_steps: int | None = None,
    components: Any = None,
    spec_override: dict[str, Any] | None = None,
) -> FiniteSampleMemorizationFixture:
    return FiniteSampleMemorizationFixture(
        case_id,
        device=device,
        seed=seed,
        recipe_name=recipe_name,
        recipe=recipe,
        recipe_overrides=recipe_overrides,
        max_steps=max_steps,
        components=components,
        spec_override=spec_override,
    )


# ---------------------------------------------------------------------------
# Fast Standalone 1-Arm / 3-Arm CLI (for Rapid Reproduction & Hill-Climbing)
# ---------------------------------------------------------------------------


def run_arm(
    name: str,
    ref: dict[str, Any],
    x_tr_pool: torch.Tensor,
    x_te_probe: torch.Tensor,
    *,
    recipe_name: str = "unified_v17",
    recipe: Recipe | None = None,
    recipe_overrides: dict[str, Any] | None = None,
    d_base: int = 128,
    finite_n: int | None = 256,
    steps: int = 1600,
    batch_size: int = 64,
    eval_every: int = 200,
    num_particles: int = 128,
    prior_sigma: float = 0.25,
    g_base: int = 48,
    z_dim: int = 64,
    seed: int = 0,
    device: str | torch.device = "cuda:0",
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute one standalone deterministic arm through public ``GANTrainer``."""
    dev = torch.device(device)
    base_recipe = get_recipe(recipe_name) if recipe is None else recipe
    updates: dict[str, Any] = {
        "num_particles": int(num_particles),
        "z_dim": int(z_dim),
        "batch_size": int(batch_size),
        "prior_kind": "mog",
        "sigma_rel": 0.0,
        "standardize": False,
        **(recipe_overrides or {}),
    }
    if base_recipe.total_steps is not None:
        updates["total_steps"] = int(steps)
    resolved = base_recipe.replace(**updates)

    g_mod = RadfordBNGenerator(z_dim=z_dim, base_channels=g_base).to(dev)
    d_mod = LeanGNResCritic32(base_ch=d_base).to(dev)
    for comp, mod in (("g", g_mod), ("d", d_mod)):
        seeds = {
            k: _seed_int(f"{comp}:{k}", seed)
            for k, p in mod.named_parameters()
            if p.requires_grad and p.numel()
        }
        init.deterministic_orthogonal_(mod, parameter_seeds=seeds)

    g_params = sum(p.numel() for p in g_mod.parameters() if p.requires_grad)
    d_params = sum(p.numel() for p in d_mod.parameters() if p.requires_grad)

    prng = torch.Generator(device=dev).manual_seed(_seed_int("prior:init", seed))
    prior = resolved.replace(prior_update="learned").make_prior(
        device=dev, dtype=torch.float32, sigma=float(prior_sigma), generator=prng, init_std=1.0
    )
    bp = unwrap_prior(prior)
    pseeds = {
        k: _seed_int(f"prior:{k}", seed)
        for k, p in bp.named_parameters()
        if p.requires_grad and p.numel()
    }
    if pseeds:
        init.deterministic_orthogonal_(bp, parameter_seeds=pseeds)
    resolved.apply_prior_policy(prior)

    trainer = GANTrainer(
        resolved,
        g_mod,
        d_mod,
        prior=prior,
        seed=seed,
        max_steps=steps,
        latent_generator=torch.Generator(device=dev).manual_seed(_seed_int("l", seed)),
        penalty_generator=torch.Generator(device=dev).manual_seed(_seed_int("p", seed)),
        noise_generator=torch.Generator(device=dev).manual_seed(_seed_int("n", seed)),
        input_noise_generator=torch.Generator(device=dev).manual_seed(_seed_int("in", seed)),
        model_generator=torch.Generator(device=dev).manual_seed(_seed_int("m", seed)),
        eval_generator=torch.Generator(device=dev).manual_seed(_seed_int("e", seed)),
        prior_noise_generator=torch.Generator(device=dev).manual_seed(_seed_int("pn", seed)),
    )

    data_rng = torch.Generator(device="cpu").manual_seed(_seed_int("stream", seed))
    idx_rng = torch.Generator(device="cpu").manual_seed(_seed_int("idx", seed))
    tr_gpu = x_tr_pool[:finite_n].to(dev) if finite_n is not None else None
    tr_probe = x_tr_pool[: min(256, finite_n or 256)]
    tr_fn = (ref["ev"].extract(tr_probe)[0] - ref["f_mu"]) / ref["f_std"]
    te_fn = (ref["ev"].extract(x_te_probe)[0] - ref["f_mu"]) / ref["f_std"]

    contrast = _pooled8_spatial_contrast(x_tr_pool[:batch_size])
    low_contrast_spatial = bool(contrast < 0.05)

    if verbose:
        ratio_s = f"{d_params / finite_n:.0f}" if finite_n else "0(inf)"
        print(
            f"\n=== {name} | recipe={resolved.name} D={d_base} ({d_params:,}) G={g_base} ({g_params:,}) "
            f"N={finite_n or 'inf'} P_D/N={ratio_s} med_nn={ref['med_nn']:.3f} "
            f"contrast={contrast:.4f} low_contrast_spatial={low_contrast_spatial} ===",
            flush=True,
        )

    perm = None
    pos = 0
    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []

    for step in range(1, steps + 1):
        if tr_gpu is None:
            x_real = sample_continuous_rgb32(batch_size, data_rng, device=dev)
        else:
            n_tr = int(tr_gpu.shape[0])
            if perm is None or pos + batch_size > n_tr:
                perm = torch.randperm(n_tr, generator=idx_rng)
                pos = 0
            x_real = tr_gpu[perm[pos : pos + batch_size].to(dev)]
            pos += batch_size

        collect = step == 1 or step % eval_every == 0 or step == steps
        trainer.step(x_real, collect_stats=collect)

        if collect:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            g_mod.eval()
            d_mod.eval()
            with torch.no_grad():
                eg = torch.Generator(device=dev).manual_seed(4242)
                zo = unwrap_prior(trainer.prior).sample(1024, generator=eg)
                z = zo[0] if isinstance(zo, tuple) else zo
                fks = torch.cat([g_mod(z[s : s + 256]).float() for s in range(0, 1024, 256)], dim=0)
                fcpu = fks.cpu()
                ff, fs = ref["ev"].extract(fcpu)
                ffn = (ff - ref["f_mu"]) / ref["f_std"]
                mu_f, cov_f = feature_moments(ffn)
                fid = float(compute_fid(ref["mu_r"], ref["cov_r"], mu_f, cov_f))
                pdr = float(compute_pixel_diversity_ratio(ref["images"], fcpu))
                ccov = compute_class_coverage(ffn, ref["centroids"], min_mass_threshold=0.02)
                spec_l1 = float((fs.mean(dim=0) - ref["spec_mean"]).abs().mean().item())
                d_to_tr = float(torch.cdist(ffn[:256], tr_fn).amin(dim=1).median().item())
                d_to_te = float(torch.cdist(ffn[:256], te_fn).amin(dim=1).median().item())
                nn_ratio = float(d_to_tr / max(d_to_te, 1e-6))
                te_rec = float(torch.cdist(te_fn, ffn).amin(dim=1).median().item())

                np_ = min(256, int(tr_probe.shape[0]))
                d_tr = d_mod(tr_probe[:np_].to(dev)).float().reshape(-1)
                d_te = d_mod(x_te_probe[:np_].to(dev)).float().reshape(-1)
                d_fk = d_mod(fks[:np_].to(dev)).float().reshape(-1)
                rv, gap, marg, acc_tr, acc_gap = _scale_invariant_rv(d_tr, d_te, d_fk)
                mtr, mte, mfk = float(d_tr.mean()), float(d_te.mean()), float(d_fk.mean())
                acc_te = acc_tr - acc_gap

                pen = trainer.penalty
                reg = getattr(pen, "regularizer", None)
                pstats = getattr(pen, "last_stats", {}) or {}
                gn = float(pstats.get("mean_grad_norm", float("nan")))
                gmode = str(getattr(reg, "_last_image_grad_mode", "unknown"))
            g_mod.train()
            d_mod.train()

            ep = (step * batch_size) / float(finite_n) if finite_n else 0.0
            dt = time.perf_counter() - t0
            row = {
                "step": step,
                "epoch": ep,
                "wall_s": dt,
                "feature_fid": fid,
                "pixel_diversity_ratio": pdr,
                "class_coverage": float(ccov["class_coverage"] / NUM_CLASSES),
                "class_mass_tv": float(ccov["class_mass_tv"]),
                "spectral_l1": spec_l1,
                "nn_gen_ratio": nn_ratio,
                "test_recall_dist": te_rec,
                "D_train": mtr,
                "D_test": mte,
                "D_fake": mfk,
                "train_test_gap": gap,
                "train_fake_margin": marg,
                "r_v": rv,
                "acc_train_gt_fake": acc_tr,
                "acc_test_gt_fake": acc_te,
                "acc_gap": acc_gap,
                "raw_grad_norm": gn,
                "grad_mode": gmode,
            }
            history.append(row)
            if verbose:
                print(
                    f"  step={step:4d} ep={ep:5.1f} t={dt:4.1f}s | "
                    f"FID={fid:6.1f} pdr={pdr:.2f} cov={row['class_coverage']:.2f} "
                    f"nn={nn_ratio:.2f} rec={te_rec:.2f} | "
                    f"D(tr/te/fk)={mtr:+5.2f}/{mte:+5.2f}/{mfk:+5.2f} gap={gap:+5.2f} r_v={rv:+5.2f} "
                    f"acc(tr/te)={acc_tr:.2f}/{acc_te:.2f} | gn={gn:.3f} mode={gmode}",
                    flush=True,
                )

    return {
        "name": name,
        "recipe": resolved.name,
        "d_base": int(d_base),
        "d_params": int(d_params),
        "g_params": int(g_params),
        "finite_n": finite_n,
        "low_contrast_spatial": low_contrast_spatial,
        "spatial_contrast_confidence": contrast,
        "grad_mode": history[-1]["grad_mode"] if history else "unknown",
        "history": history,
        "final": history[-1] if history else {},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 3-curve finite-sample critic memorization reproducer.")
    ap.add_argument("--recipe", type=str, default="unified_v17")
    ap.add_argument("--arms", type=str, default="ABC")
    ap.add_argument("--finite-n", type=int, default=256)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--small-d", type=int, default=24)
    ap.add_argument("--large-d", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--json-out", type=str, default="")
    args = ap.parse_args()

    ref = build_reference()
    x_tr, x_te = _sample_train_and_test_pools(args.seed, finite_n=max(args.finite_n, 256), test_n=256)

    results: dict[str, Any] = {}
    if "A" in args.arms:
        results["arm_a"] = run_arm(
            "Arm A (Large D, N=inf)", ref, x_tr, x_te,
            recipe_name=args.recipe, d_base=args.large_d, finite_n=None,
            steps=args.steps, batch_size=args.batch_size, eval_every=args.eval_every,
            seed=args.seed, device=args.device,
        )
    if "B" in args.arms:
        results["arm_b"] = run_arm(
            "Arm B (Small D, finite N)", ref, x_tr, x_te,
            recipe_name=args.recipe, d_base=args.small_d, finite_n=args.finite_n,
            steps=args.steps, batch_size=args.batch_size, eval_every=args.eval_every,
            seed=args.seed, device=args.device,
        )
    if "C" in args.arms:
        results["arm_c"] = run_arm(
            "Arm C (Large D, finite N)", ref, x_tr, x_te,
            recipe_name=args.recipe, d_base=args.large_d, finite_n=args.finite_n,
            steps=args.steps, batch_size=args.batch_size, eval_every=args.eval_every,
            seed=args.seed, device=args.device,
        )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
