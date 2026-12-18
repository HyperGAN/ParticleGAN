"""Exp 3: Small-batch (``B < 6``) Law 2.4 ETC bypass + ``observe_scale`` plug-in bias & ``obs_metric`` ``B=2`` flip.

Strictly UNCONDITIONED via stock ``particlegan.GANTrainer`` (``has_cont_cond=False``) using
GroupNorm generator ``RadfordGNGenerator`` (zero BN confound at ``B=2``). Cleanly separates:
  1. ``critic.py:1136-1143`` ``observe_scale`` ``sqrt(2/B)`` plug-in bias locking ``p_mem = 0`` at small ``B``.
  2. ``critic.py:1202, 1480`` ``prepare_step_etc`` / pre-hook hard ``B < 6`` / ``B < 4`` gate.
  3. ``obs_metric.py:1066`` ``compute_spatial_contrast_confidence`` returning ``1.0`` for ``B < 4``
     (silently enabling 3072-D pixel ``t1c`` OT on ``32x32x3`` ONLY at ``B = 2``).

Arms:
  - ``3A_ctrl_b64`` (Positive Control, 32x32, ``spatial_cap=1.0``, ``N=128, B=64, 1600`` steps)
  - ``3A_stream_b4`` (Streaming Control, 32x32, ``N=inf, B=4, 3200`` steps)
  - ``3A_b4`` (Primary, 32x32, ``N=128, B=4, 3200`` steps, ``t1c_ot_active==False``)
  - ``3A_stream_b2`` (Streaming Control, 32x32, ``N=inf, B=2, 3200`` steps, logs ``t1c_ot_active``)
  - ``3A_b2`` (Primary, 32x32, ``N=128, B=2, 3200`` steps, logs ``t1c_ot_active``)
  - ``3A_rgb48_ctrl_b64`` (Positive Control, 48x48 ``dim=6912>4096``, ``N=128, B=64, 1600`` steps)
  - ``3A_rgb48_b2`` (Primary, 48x48 ``dim=6912>4096``, ``N=128, B=2, 3200`` steps, ``t1c_ot_active==False``)
  - ``3B_nocap_ctrl_b64`` (Control, 32x32 ``spatial_cap=0.0`` 48ch+MLP critic ``P_D~2M``, ``N=128, B=64``)
  - ``3B_nocap_b4`` (Primary Tie-Breaker, 32x32 ``spatial_cap=0.0``, ``N=128, B=4``)
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from benchmarks.cifar_toy.metrics import (
    compute_class_coverage,
    compute_fid,
    compute_pixel_diversity_ratio,
    feature_moments,
)
from benchmarks.toy_audit.api_bn_dcgan_rgb32 import (
    IMAGE_CHANNELS,
    NUM_CLASSES,
    sample_continuous_rgb32,
)
from benchmarks.toy_audit.api_finite_sample_memorization import (
    LeanGNResBlock,
    LeanGNResCritic32,
    build_reference,
)
from experiments.forge.rng import NamedStreams
from experiments.slider_laws.common import (
    EpochBatcher,
    OUTCOME_FAIL,
    OUTCOME_PASS,
    PROTOCOL_SEED,
    RadfordGNGenerator,
    SCHEMA_VERSION,
    T1COTMonitor,
    collect_mechanism_telemetry,
    deterministic_scope,
    eval_schedule,
    evaluate_bounds,
    exact_critic_slope_median,
    grade_sustained_observations,
    init_module_deterministic,
    log_line,
    make_deterministic_prior,
    make_stock_unified_v20,
    resolve_device,
    run_scorer_controls,
    runtime_cohort,
    sample_continuous_rgb48_from_32,
    scale_invariant_rv,
)
from particlegan import GANTrainer

EXPERIMENT_ID = "exp3_etc"
TITLE = "Exp 3: Small-Batch (B < 6) Law 2.4 ETC Bypass & observe_scale/obs_metric B<6 Defects"
LAWS = ["principle_c_generalization", "principle_b_plugin_bias", "law2_gen"]

THRESHOLDS_FINITE: list[tuple[str, str, float]] = [
    ("finite_fraction", "==", 1.0),
    ("feature_fid", "<=", 45.0),
    ("pixel_diversity_ratio", ">=", 0.75),
    ("pixel_diversity_ratio", "<=", 1.25),
    ("class_coverage", ">=", 0.90),
    ("nn_gen_ratio", ">=", 0.85),
    ("r_v", "<=", 0.45),
    ("acc_gap", "<=", 0.25),
    ("critic_slope_med", ">=", 0.01),
]

THRESHOLDS_STREAM: list[tuple[str, str, float]] = [
    ("finite_fraction", "==", 1.0),
    ("feature_fid", "<=", 45.0),
    ("class_coverage", ">=", 0.90),
    ("nn_gen_ratio", ">=", 0.85),
    ("critic_slope_med", ">=", 0.01),
]

# Tie-breaker 3B (spatial_cap=0.0, ETC-only defense): primarily guards against empirical-atom copying & breakout
THRESHOLDS_NOCAP: list[tuple[str, str, float]] = [
    ("finite_fraction", "==", 1.0),
    ("feature_fid", "<=", 55.0),
    ("nn_gen_ratio", ">=", 0.85),
    ("r_v", "<=", 0.65),
    ("acc_gap", "<=", 0.35),
    ("critic_slope_med", ">=", 0.01),
]

ARM_SPECS: dict[str, dict[str, Any]] = {
    "3A_ctrl_b64": {
        "role": "positive_control",
        "image_size": 32,
        "critic_kind": "wide_gn_res",
        "finite_n": 128,
        "batch_size": 64,
        "steps": 1600,
        "expect_t1c_off": True,
        "thresholds": THRESHOLDS_FINITE,
    },
    "3A_stream_b4": {
        "role": "control",
        "image_size": 32,
        "critic_kind": "wide_gn_res",
        "finite_n": None,
        "batch_size": 4,
        "steps": 3200,
        "expect_t1c_off": True,
        "thresholds": THRESHOLDS_STREAM,
    },
    "3A_b4": {
        "role": "primary",
        "image_size": 32,
        "critic_kind": "wide_gn_res",
        "finite_n": 128,
        "batch_size": 4,
        "steps": 3200,
        "expect_t1c_off": True,
        "thresholds": THRESHOLDS_FINITE,
    },
    "3A_stream_b2": {
        "role": "control",
        "image_size": 32,
        "critic_kind": "wide_gn_res",
        "finite_n": None,
        "batch_size": 2,
        "steps": 3200,
        "expect_t1c_off": False,  # obs_metric.py:1066 defect monitored explicitly
        "thresholds": THRESHOLDS_STREAM,
    },
    "3A_b2": {
        "role": "primary",
        "image_size": 32,
        "critic_kind": "wide_gn_res",
        "finite_n": 128,
        "batch_size": 2,
        "steps": 3200,
        "expect_t1c_off": False,  # obs_metric.py:1066 defect monitored explicitly
        "thresholds": THRESHOLDS_FINITE,
    },
    "3A_rgb48_ctrl_b64": {
        "role": "positive_control",
        "image_size": 48,
        "critic_kind": "wide_gn_res48",
        "finite_n": 128,
        "batch_size": 64,
        "steps": 1600,
        "expect_t1c_off": True,
        "thresholds": THRESHOLDS_FINITE,
    },
    "3A_rgb48_b2": {
        "role": "primary",
        "image_size": 48,
        "critic_kind": "wide_gn_res48",
        "finite_n": 128,
        "batch_size": 2,
        "steps": 3200,
        "expect_t1c_off": True,
        "thresholds": THRESHOLDS_FINITE,
    },
    "3B_nocap_ctrl_b64": {
        "role": "control",
        "image_size": 32,
        "critic_kind": "nocap_conv_mlp",
        "finite_n": 128,
        "batch_size": 64,
        "steps": 1600,
        "expect_t1c_off": True,
        "thresholds": THRESHOLDS_NOCAP,
    },
    "3B_nocap_b4": {
        "role": "primary",
        "image_size": 32,
        "critic_kind": "nocap_conv_mlp",
        "finite_n": 128,
        "batch_size": 4,
        "steps": 3200,
        "expect_t1c_off": True,
        "thresholds": THRESHOLDS_NOCAP,
    },
}


class LeanGNResCritic48(nn.Module):
    """48x48x3 (``dim=6912 > 4096``) counterpart of ``LeanGNResCritic32`` (``spatial_cap=1.0``)."""

    def __init__(self, base_ch: int = 128) -> None:
        super().__init__()
        c = int(base_ch)
        self.base_channels = c
        self.stem = nn.Conv2d(IMAGE_CHANNELS, c, 4, stride=2, padding=1, bias=True)  # 48->24
        self.b1 = LeanGNResBlock(c, c * 2)
        self.b2 = LeanGNResBlock(c * 2, c * 2)
        self.d3 = nn.Conv2d(c * 2, c * 2, 4, stride=2, padding=1, bias=True)  # 12->6
        self.head = nn.Linear((c * 2) * 6 * 6, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b1(self.stem(x))
        h = F.avg_pool2d(h, 2)  # 24->12
        h = self.b2(h)
        h = F.silu(self.d3(h))  # 6x6
        return self.head(h.flatten(1)).reshape(-1, 1)


class NarrowConvMLPCritic32(nn.Module):
    """Overcapacity 32x32 critic with ``max(min(out_ch, in_ch)) == 48`` so ``_critic_spatial_cap == 0.0``.

    Total params ~1.93M (``P_D / 128 ~ 15,000``), making ETC the SOLE Law 2.4 defense.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(IMAGE_CHANNELS, 48, 4, stride=2, padding=1, bias=True),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=False),
            nn.Conv2d(48, 48, 4, stride=2, padding=1, bias=True),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=False),
            nn.Conv2d(48, 48, 4, stride=2, padding=1, bias=True),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=False),
        )
        self.mlp = nn.Sequential(
            nn.Linear(48 * 4 * 4, 1024),
            nn.SiLU(inplace=False),
            nn.Linear(1024, 1024),
            nn.SiLU(inplace=False),
            nn.Linear(1024, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x).flatten(1)
        return self.mlp(h).reshape(-1, 1)


def _to_eval32(imgs: torch.Tensor) -> torch.Tensor:
    if imgs.shape[-2:] == (32, 32):
        return imgs
    return F.interpolate(imgs, size=(32, 32), mode="bilinear", align_corners=False)


def _build_ref48(ref: dict[str, Any]) -> dict[str, Any]:
    """Build matched reference statistics for 48x48 arms after the exact ``32->48->32`` roundtrip.

    Eliminates bilinear low-pass roundtrip FID inflation (~36 FID against raw 32x32 ``ref``).
    """
    imgs48 = F.interpolate(ref["images"], size=(48, 48), mode="bilinear", align_corners=False)
    imgs_rt = _to_eval32(imgs48)
    ff, _ = ref["ev"].extract(imgs_rt)
    f_mu = ff.mean(dim=0, keepdim=True)
    f_std = ff.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-3)
    fn = (ff - f_mu) / f_std
    mu_r, cov_r = feature_moments(fn)
    lbls = ref["labels"]
    centroids = torch.stack([fn[lbls == c].mean(dim=0) for c in range(NUM_CLASSES)], dim=0)
    return {
        "ev": ref["ev"],
        "images": imgs_rt,
        "labels": lbls,
        "f_mu": f_mu,
        "f_std": f_std,
        "mu_r": mu_r,
        "cov_r": cov_r,
        "centroids": centroids,
    }


def score_exp3_arm(
    samples: torch.Tensor,
    *,
    ref: dict[str, Any],
    tr_fn: torch.Tensor,
    te_fn: torch.Tensor,
    x_tr_probe: torch.Tensor,
    x_te_probe: torch.Tensor,
    thresholds: list[tuple[str, str, float]],
    critic: nn.Module | None = None,
    critic_logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    slope_override: float | None = None,
) -> dict[str, Any]:
    """Score one Exp 3 arm (supports both 32x32 and 48x48 via exact evaluator downsampling)."""
    fake_raw = samples.detach().cpu().float()
    fin_frac = float(torch.isfinite(fake_raw).float().mean().item())
    if fin_frac < 1.0:
        metrics = {
            "finite_fraction": fin_frac,
            "feature_fid": float("inf"),
            "pixel_diversity_ratio": 0.0,
            "class_coverage": 0.0,
            "nn_gen_ratio": 0.0,
            "r_v": float("inf"),
            "acc_gap": 1.0,
            "critic_slope_med": 0.0,
        }
        return {"metrics": metrics, **evaluate_bounds(metrics, thresholds)}

    fake32 = _to_eval32(fake_raw)
    ff, _ = ref["ev"].extract(fake32)
    ffn = (ff - ref["f_mu"]) / ref["f_std"]
    mu_f, cov_f = feature_moments(ffn)
    fid = float(compute_fid(ref["mu_r"], ref["cov_r"], mu_f, cov_f))
    pdr = float(compute_pixel_diversity_ratio(ref["images"], fake32))
    ccov = compute_class_coverage(ffn, ref["centroids"], min_mass_threshold=0.02)
    n_nn = min(256, int(ffn.shape[0]))
    d_to_tr = float(torch.cdist(ffn[:n_nn], tr_fn).amin(dim=1).median().item())
    d_to_te = float(torch.cdist(ffn[:n_nn], te_fn).amin(dim=1).median().item())
    nn_ratio = float(d_to_tr / max(d_to_te, 1e-6))

    if critic_logits is not None:
        d_tr, d_te, d_fk = critic_logits
        slope_med = float(0.0 if slope_override is None else slope_override)
    elif critic is not None:
        was_tr = critic.training
        critic.eval()
        try:
            dev = next(critic.parameters()).device
            np_ = min(128, int(x_tr_probe.shape[0]), int(x_te_probe.shape[0]), int(fake_raw.shape[0]))
            with torch.no_grad():
                d_tr = critic(x_tr_probe[:np_].to(dev)).float().reshape(-1).cpu()
                d_te = critic(x_te_probe[:np_].to(dev)).float().reshape(-1).cpu()
                d_fk = critic(fake_raw[:np_].to(dev)).float().reshape(-1).cpu()
            slope_med = exact_critic_slope_median(critic, x_tr_probe[:np_], fake_raw[:np_], max_samples=32)
        finally:
            critic.train(was_tr)
    else:
        d_tr = d_te = d_fk = torch.zeros(16)
        slope_med = 0.0

    r_v, gap, margin, acc_tr, acc_gap = scale_invariant_rv(d_tr, d_te, d_fk)
    metrics = {
        "finite_fraction": fin_frac,
        "feature_fid": fid,
        "pixel_diversity_ratio": pdr,
        "class_coverage": float(ccov["class_coverage"] / float(NUM_CLASSES)),
        "nn_gen_ratio": nn_ratio,
        "r_v": r_v,
        "train_test_gap": gap,
        "train_fake_margin": margin,
        "acc_train_gt_fake": acc_tr,
        "acc_gap": acc_gap,
        "critic_slope_med": slope_med,
    }
    return {"metrics": metrics, **evaluate_bounds(metrics, thresholds)}


def exp3_scorer_controls(seed: int = PROTOCOL_SEED) -> dict[str, Any]:
    """Oracle PASS (32x32 + 48x48 matched roundtrip) and destructive FAIL controls for Exp 3's scorer."""
    ref = build_reference()
    ref48 = _build_ref48(ref)
    streams = NamedStreams(seed, device="cpu")
    x_tr = sample_continuous_rgb32(128, streams.generator("data", component="e3_sc", purpose="tr", device="cpu"))
    x_te = sample_continuous_rgb32(128, streams.generator("data", component="e3_sc", purpose="te", device="cpu"))
    x_ho = sample_continuous_rgb32(512, streams.generator("eval", component="e3_sc", purpose="ho", device="cpu"))
    x_tr48 = F.interpolate(x_tr, size=(48, 48), mode="bilinear", align_corners=False)
    x_te48 = F.interpolate(x_te, size=(48, 48), mode="bilinear", align_corners=False)
    x_ho48 = F.interpolate(x_ho, size=(48, 48), mode="bilinear", align_corners=False)
    tr_fn = (ref["ev"].extract(x_tr)[0] - ref["f_mu"]) / ref["f_std"]
    te_fn = (ref["ev"].extract(x_te)[0] - ref["f_mu"]) / ref["f_std"]
    tr_fn48 = (ref48["ev"].extract(_to_eval32(x_tr48))[0] - ref48["f_mu"]) / ref48["f_std"]
    te_fn48 = (ref48["ev"].extract(_to_eval32(x_te48))[0] - ref48["f_mu"]) / ref48["f_std"]
    g_l = streams.generator("eval", component="e3_sc", purpose="logits", device="cpu")
    healthy_l = (
        torch.randn((128,), generator=g_l) * 0.4 + 0.15,
        torch.randn((128,), generator=g_l) * 0.4 + 0.14,
        torch.randn((128,), generator=g_l) * 0.4 - 0.15,
    )
    mem_l = (
        torch.randn((128,), generator=g_l) * 0.35 + 1.5,
        torch.randn((128,), generator=g_l) * 0.35 - 1.2,
        torch.randn((128,), generator=g_l) * 0.35 - 0.8,
    )
    copied = x_tr.repeat(4, 1, 1, 1)[:512]
    copied48 = x_tr48.repeat(4, 1, 1, 1)[:512]
    nan_x = x_ho.clone()
    nan_x[0, 0, 0, 0] = float("nan")
    kw = dict(ref=ref, tr_fn=tr_fn, te_fn=te_fn, x_tr_probe=x_tr, x_te_probe=x_te, thresholds=THRESHOLDS_FINITE)
    kw48 = dict(
        ref=ref48, tr_fn=tr_fn48, te_fn=te_fn48, x_tr_probe=x_tr48, x_te_probe=x_te48, thresholds=THRESHOLDS_FINITE
    )
    return run_scorer_controls(
        {
            "oracle_generalizing_pass": (
                True,
                lambda: score_exp3_arm(x_ho, critic_logits=healthy_l, slope_override=0.35, **kw),
            ),
            "oracle_rgb48_pass": (
                True,
                lambda: score_exp3_arm(x_ho48, critic_logits=healthy_l, slope_override=0.35, **kw48),
            ),
            "destructive_train_copy_fail": (
                False,
                lambda: score_exp3_arm(copied, critic_logits=healthy_l, slope_override=0.35, **kw),
            ),
            "destructive_rgb48_copy_fail": (
                False,
                lambda: score_exp3_arm(copied48, critic_logits=healthy_l, slope_override=0.35, **kw48),
            ),
            "destructive_memorizing_critic_fail": (
                False,
                lambda: score_exp3_arm(x_ho, critic_logits=mem_l, slope_override=0.80, **kw),
            ),
            "destructive_nonfinite_fail": (
                False,
                lambda: score_exp3_arm(nan_x, critic_logits=healthy_l, slope_override=0.35, **kw),
            ),
        }
    )


def _build_critic(kind: str) -> nn.Module:
    if kind == "wide_gn_res":
        return LeanGNResCritic32(base_ch=128)
    if kind == "wide_gn_res48":
        return LeanGNResCritic48(base_ch=128)
    if kind == "nocap_conv_mlp":
        return NarrowConvMLPCritic32()
    raise ValueError(f"unknown critic kind: {kind!r}")


def _run_exp3_arm(
    arm_id: str,
    *,
    dev: torch.device,
    seed: int,
    smoke: bool,
    recipe_name: str,
    ref32: dict[str, Any],
    ref48: dict[str, Any],
    x_tr32: torch.Tensor,
    x_te32: torch.Tensor,
    x_tr48: torch.Tensor,
    x_te48: torch.Tensor,
    tr_fn32: torch.Tensor,
    te_fn32: torch.Tensor,
    tr_fn48: torch.Tensor,
    te_fn48: torch.Tensor,
) -> dict[str, Any]:
    ts = time.perf_counter()
    spec = ARM_SPECS[arm_id]
    img_sz = int(spec["image_size"])
    batch_size = min(int(spec["batch_size"]), 8) if smoke else int(spec["batch_size"])
    total_steps = 4 if smoke else int(spec["steps"])
    num_obs = 2 if smoke else 16
    min_stable = 1 if smoke else 3
    eval_samples = 32 if smoke else 1024
    sched = set(eval_schedule(total_steps, num_obs))

    streams = NamedStreams(seed, device=dev)
    recipe, _ = make_stock_unified_v20(
        z_dim=64,
        num_particles=128,
        batch_size=batch_size,
        total_steps=total_steps,
        prior_kind="mog",
        standardize=False,
        recipe_name=recipe_name,
    )
    g_mod = RadfordGNGenerator(z_dim=64, base_channels=48, image_size=img_sz)
    d_mod = _build_critic(str(spec["critic_kind"]))
    init_g = init_module_deterministic(g_mod, streams=streams, tag=f"{arm_id}_G", device=dev)
    init_d = init_module_deterministic(d_mod, streams=streams, tag=f"{arm_id}_D", device=dev)
    prior = make_deterministic_prior(recipe, sigma=0.25, device=dev, streams=streams, tag=arm_id)
    trainer = GANTrainer(
        recipe,
        g_mod,
        d_mod,
        prior=prior,
        seed=seed,
        max_steps=total_steps,
        latent_generator=streams.generator("prior", component=f"{arm_id}_lat", purpose="idx", device=dev),
        penalty_generator=streams.generator("noise", component=f"{arm_id}_pen", purpose="pen", device=dev),
        noise_generator=streams.generator("noise", component=f"{arm_id}_out", purpose="out", device=dev),
        input_noise_generator=streams.generator("noise", component=f"{arm_id}_in", purpose="in", device=dev),
        model_generator=streams.generator("noise", component=f"{arm_id}_mod", purpose="mod", device=dev),
        eval_generator=streams.generator("eval", component=f"{arm_id}_ev", purpose="ev", device=dev),
        prior_noise_generator=streams.generator("noise", component=f"{arm_id}_pn", purpose="pn", device=dev),
    )
    t1c_mon = T1COTMonitor(trainer.loss)

    # Passive read-only ETC activation observer before GANTrainer's finally: clear_step_etc()
    rec = trainer.opt_d.record
    orig_prep = rec.prepare_step_etc
    etc_obs = {"active_steps": 0, "max_rho": 0.0, "last_active": False, "last_rho": 0.0}

    def _obs_prep(x_real: Any) -> None:
        orig_prep(x_real)
        act = bool(getattr(rec, "_etc_active", False))
        rho_t = getattr(rec, "_etc_eff_rho", None)
        rho_f = float(rho_t.item()) if isinstance(rho_t, torch.Tensor) else 0.0
        etc_obs["last_active"] = act
        etc_obs["last_rho"] = rho_f
        if act:
            etc_obs["active_steps"] += 1
            etc_obs["max_rho"] = max(etc_obs["max_rho"], rho_f)

    rec.prepare_step_etc = _obs_prep  # type: ignore[method-assign]

    d_rng = streams.generator("data", component=f"{arm_id}_d", purpose="batches", device="cpu")
    g_rng = streams.generator("data", component=f"{arm_id}_g", purpose="batches", device="cpu")
    x_tr_pool = x_tr32 if img_sz == 32 else x_tr48
    x_te_pool = x_te32 if img_sz == 32 else x_te48
    ref_arm = ref32 if img_sz == 32 else ref48
    tr_fn_arm = tr_fn32 if img_sz == 32 else tr_fn48
    te_fn_arm = te_fn32 if img_sz == 32 else te_fn48
    x_tr_dev = x_tr_pool.to(dev)
    n_pool = int(x_tr_pool.shape[0])
    finite_n = spec["finite_n"]
    batcher_d = EpochBatcher(n_pool, batch_size, d_rng) if finite_n is not None else None
    batcher_g = EpochBatcher(n_pool, batch_size, g_rng) if finite_n is not None else None

    observations: list[dict[str, Any]] = []
    last_telem: dict[str, Any] = {}
    max_pmem_seen = 0.0
    min_push_res_seen = float("inf")

    for step_idx in range(1, total_steps + 1):
        if finite_n is None:
            if img_sz == 32:
                real_d = sample_continuous_rgb32(batch_size, d_rng, device=dev)
                real_g = sample_continuous_rgb32(batch_size, g_rng, device=dev)
            else:
                real_d = sample_continuous_rgb48_from_32(batch_size, d_rng, device=dev)
                real_g = sample_continuous_rgb48_from_32(batch_size, g_rng, device=dev)
        else:
            assert batcher_d is not None and batcher_g is not None
            id_d = batcher_d.next_indices()
            id_g = batcher_g.next_indices()
            real_d = x_tr_dev[id_d]
            real_g = x_tr_dev[id_g]

        trainer.step(real_d, generator_real=real_g)

        if step_idx in sched:
            was_g = trainer.G.training
            trainer.G.eval()
            chunks = []
            with torch.no_grad():
                ev_l = streams.generator("eval", component=f"{arm_id}_s_l", purpose="lat", device=dev)
                ev_k = streams.generator("eval", component=f"{arm_id}_s_k", purpose="kn", device=dev)
                for off in range(0, eval_samples, 128):
                    n_c = min(128, eval_samples - off)
                    z_ev, _ = trainer.prior.sample(n_c, generator=ev_l, noise_generator=ev_k)
                    chunks.append(trainer.G(z_ev).detach().cpu())
            fake_ev = torch.cat(chunks, dim=0)
            trainer.G.train(was_g)

            scored = score_exp3_arm(
                fake_ev,
                ref=ref_arm,
                tr_fn=tr_fn_arm,
                te_fn=te_fn_arm,
                x_tr_probe=x_tr_pool,
                x_te_probe=x_te_pool,
                thresholds=spec["thresholds"],
                critic=trainer.D,
            )
            cur_pm = float(getattr(rec, "p_mem", 0.0))
            cur_pr = float(getattr(rec, "ema_push_res", 0.0))
            max_pmem_seen = max(max_pmem_seen, cur_pm)
            min_push_res_seen = min(min_push_res_seen, cur_pr)
            last_telem = collect_mechanism_telemetry(
                trainer.opt_g,
                trainer.opt_d,
                t1c_monitor=t1c_mon,
                extra={
                    "has_cont_cond": False,
                    "batch_size": int(batch_size),
                    "image_size": int(img_sz),
                    "finite_n": finite_n,
                    "critic_kind": str(spec["critic_kind"]),
                    "etc_active": bool(etc_obs["last_active"]),
                    "etc_eff_rho": float(etc_obs["last_rho"]),
                    "etc_active_steps": int(etc_obs["active_steps"]),
                    "etc_max_rho": float(etc_obs["max_rho"]),
                    "max_pmem_seen": float(max_pmem_seen),
                    "min_ema_push_res_seen": float(min_push_res_seen),
                    "t1c_ot_call_fraction": float(t1c_mon.calls / float(max(1, step_idx))),
                    "expect_t1c_off": bool(spec["expect_t1c_off"]),
                },
            )
            observations.append({"step": step_idx, "metrics": scored["metrics"], "telemetry": last_telem})
            log_line(
                f"[exp3] arm={arm_id} step={step_idx}/{total_steps} fid={scored['metrics']['feature_fid']:.1f} "
                f"rv={scored['metrics']['r_v']:.3f} nn={scored['metrics']['nn_gen_ratio']:.3f} "
                f"pr={cur_pr:.3f} pmem={cur_pm:.3f} etc={etc_obs['active_steps']} "
                f"t1c_ot={last_telem['t1c_ot_active']}"
            )
    t1c_mon.close()
    grade = grade_sustained_observations(
        observations, spec["thresholds"], min_stable_checks=min_stable, total_steps=total_steps
    )
    return {
        "role": spec["role"],
        "outcome": grade["outcome"],
        "passed": grade["passed"],
        "failed_bounds": grade["failed_bounds"],
        "min_margin": grade["min_margin"],
        "final_passed": grade["final_passed"],
        "final_min_margin": grade["final_min_margin"],
        "suffix_min_margin": grade["suffix_min_margin"],
        "first_pass_step": grade["first_pass_step"],
        "first_pass_step_fraction": grade["first_pass_step_fraction"],
        "final_metrics": observations[-1]["metrics"],
        "telemetry": last_telem,
        "observations": observations,
        "recipe": recipe.to_dict(),
        "init_info": {"G": init_g, "D": init_d},
        "precision": {
            "requested_training_precision": str(recipe.training_precision),
            "bf16_generator": bool(trainer._bf16_generator),
            "bf16_discriminator": bool(trainer._noisy_D.bf16),
            "effective_precision": (
                "bf16_channels_last" if (trainer._bf16_generator or trainer._noisy_D.bf16) else "float32"
            ),
        },
        "elapsed_seconds": round(time.perf_counter() - ts, 3),
    }


def run_experiment(
    *,
    device: str = "cpu",
    seed: int = PROTOCOL_SEED,
    smoke: bool = False,
    recipe_name: str = "unified_v20",
    arms: Sequence[str] | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Exp 3 (small-batch ``B < 6`` ETC + ``observe_scale`` + ``obs_metric`` isolation)."""
    _ = out_dir
    t0 = time.perf_counter()
    dev = resolve_device(device)
    selected = list(ARM_SPECS.keys()) if not arms else [a for a in arms if a in ARM_SPECS]
    if not selected:
        raise ValueError(f"no valid Exp 3 arms in {arms!r}; valid={list(ARM_SPECS)}")

    with deterministic_scope(seed=seed, device=dev):
        scorer_ctrl = exp3_scorer_controls(seed=seed)
        if not scorer_ctrl["all_matched"]:
            raise RuntimeError(f"Exp 3 scorer controls failed: {scorer_ctrl}")
        ref32 = build_reference()
        ref48 = _build_ref48(ref32)
        ps = NamedStreams(seed, device="cpu")
        x_tr32 = sample_continuous_rgb32(128, ps.generator("data", component="e3_pool", purpose="tr", device="cpu"))
        x_te32 = sample_continuous_rgb32(128, ps.generator("data", component="e3_pool", purpose="te", device="cpu"))
        x_tr48 = F.interpolate(x_tr32, size=(48, 48), mode="bilinear", align_corners=False)
        x_te48 = F.interpolate(x_te32, size=(48, 48), mode="bilinear", align_corners=False)
        tr_fn32 = (ref32["ev"].extract(x_tr32)[0] - ref32["f_mu"]) / ref32["f_std"]
        te_fn32 = (ref32["ev"].extract(x_te32)[0] - ref32["f_mu"]) / ref32["f_std"]
        tr_fn48 = (ref48["ev"].extract(_to_eval32(x_tr48))[0] - ref48["f_mu"]) / ref48["f_std"]
        te_fn48 = (ref48["ev"].extract(_to_eval32(x_te48))[0] - ref48["f_mu"]) / ref48["f_std"]

        arm_results: dict[str, Any] = {}
        for arm_id in selected:
            arm_results[arm_id] = _run_exp3_arm(
                arm_id,
                dev=dev,
                seed=seed,
                smoke=smoke,
                recipe_name=recipe_name,
                ref32=ref32,
                ref48=ref48,
                x_tr32=x_tr32,
                x_te32=x_te32,
                x_tr48=x_tr48,
                x_te48=x_te48,
                tr_fn32=tr_fn32,
                te_fn32=te_fn32,
                tr_fn48=tr_fn48,
                te_fn48=te_fn48,
            )

    prim_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] == "primary"}
    ctrl_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] in ("positive_control", "control")}
    subsuite_defs: dict[str, tuple[str, list[str]]] = {
        "3A_b4": ("3A_b4", ["3A_ctrl_b64", "3A_stream_b4"]),
        "3A_b2": ("3A_b2", ["3A_ctrl_b64"]),  # 3A_stream_b2 is defect-exposed (obs_metric.py:1066)
        "3A_rgb48_b2": ("3A_rgb48_b2", ["3A_rgb48_ctrl_b64"]),
        "3B_nocap_b4": ("3B_nocap_b4", ["3B_nocap_ctrl_b64"]),
    }
    subsuite_verdicts: dict[str, str] = {}
    if not smoke:
        for ss_name, (p_key, c_keys) in subsuite_defs.items():
            if p_key not in arm_results:
                continue
            present_ctrls = [ck for ck in c_keys if ck in arm_results]
            c_ok = all(arm_results[ck]["outcome"] == OUTCOME_PASS for ck in present_ctrls)
            if not c_ok:
                subsuite_verdicts[ss_name] = "INCONCLUSIVE_CONTROL_FAIL"
            elif arm_results[p_key]["outcome"] == OUTCOME_FAIL:
                subsuite_verdicts[ss_name] = "CONFIRMED_FAIL"
            else:
                subsuite_verdicts[ss_name] = "FALSIFIED"

    if smoke:
        v_status = "SMOKE_OK"
        v_summary = f"smoke complete ({len(arm_results)} arms)"
    else:
        confirmed = [k for k, v in subsuite_verdicts.items() if v == "CONFIRMED_FAIL"]
        falsified = [k for k, v in subsuite_verdicts.items() if v == "FALSIFIED"]
        inconc = [k for k, v in subsuite_verdicts.items() if v == "INCONCLUSIVE_CONTROL_FAIL"]
        if confirmed:
            v_status = "CONFIRMED_FAIL"
            v_summary = (
                f"Subsuites CONFIRMED_FAIL={confirmed}; FALSIFIED={falsified}; INCONCLUSIVE={inconc}"
            )
        elif subsuite_verdicts and len(falsified) == len(subsuite_verdicts):
            v_status = "FALSIFIED"
            v_summary = f"All evaluated small-batch subsuites PASSED: {subsuite_verdicts}"
        else:
            v_status = "INCONCLUSIVE_CONTROL_FAIL"
            v_summary = f"Control failure without confirmed primary fail: {subsuite_verdicts}; controls={ctrl_out}"

    rec_sample, _ = make_stock_unified_v20(
        z_dim=64, num_particles=128, batch_size=64, total_steps=1600, recipe_name=recipe_name
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "title": TITLE,
        "laws": LAWS,
        "seed": int(seed),
        "smoke": bool(smoke),
        "recipe_name": str(recipe_name),
        "cohort": runtime_cohort(dev, rec_sample),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "scorer_controls": scorer_ctrl,
        "arms": arm_results,
        "verdict": {
            "status": v_status,
            "summary": v_summary,
            "primary_outcomes": prim_out,
            "control_outcomes": ctrl_out,
            "subsuite_verdicts": subsuite_verdicts,
        },
    }
