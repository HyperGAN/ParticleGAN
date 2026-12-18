"""Exp 2: Continuous-conditioned finite-sample overcapacity critic memorization (`has_cont_cond=True`).

Isolates PR #748 Gap 2 (``loss.py:4122-4131``, ``critic.py:871-1042``, ``penalty.py:3131-3180``)
under Law 2.4 (``law2_gen``, Principle C) with unmodified stock ``unified_v20``:
  - Uses a wide 4D spatial Conv2d critic (``spatial_cap = 1.0`` at ``base_ch = 128``;
    ``P_D ~ 3.2M``, ``P_D / N ~ 12,500``) taking ``D(x, c)`` as 2 positional args.
  - Uses ``B = 64, N = 256, steps = 1600`` (matching ``cap_finite_sample_critic_memorization``
    so ``sqrt(2/B) = 0.177 < _MEM_PUSH_HI = 0.22``).
  - Does NOT manually call ``prepare_step_etc`` in the conditional host (recipe owns all
    interventions; ``x``-only ETC across differing ``c`` destroys conditional pairing).
  - Arms:
      * ``2U_uncond_ctrl`` (Positive Control): Unconditioned ``GANTrainer``, Large-D, ``N=256, B=64``.
      * ``2A_cond_stream_largeD`` (Control): Cont-cond Large-D, streaming ``N=inf, B=64``.
      * ``2B_cond_finite_smallD`` (Control): Cont-cond Small-D (``base_ch=24``), ``N=256, B=64``.
      * ``2C_cond_finite_largeD`` (Primary): Cont-cond Large-D (``base_ch=128``), ``N=256, B=64``.
"""
from __future__ import annotations

import math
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
    IMAGE_SIZE,
    NUM_CLASSES,
    RadfordBNGenerator,
    _PALETTES,
    _coord_grid,
)
from benchmarks.toy_audit.api_finite_sample_memorization import (
    LeanGNResBlock,
    LeanGNResCritic32,
    build_reference,
)
from experiments.forge.rng import NamedStreams
from experiments.slider_laws.common import (
    ComponentPrecisionHelper,
    EpochBatcher,
    OUTCOME_FAIL,
    OUTCOME_PASS,
    PROTOCOL_SEED,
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
    scale_invariant_rv,
)
from particlegan import (
    GANTrainer,
    UpdatePolicy,
    bind_formulation_records,
    critic_g_step_mode,
)
from particlegan.optim.constraint_geometry import constraint_geometry_backward

EXPERIMENT_ID = "exp2_ada"
TITLE = "Exp 2: Cont-Cond Finite-Sample Critic Memorization (ADA / Stage-2 R1 Bypass)"
LAWS = ["principle_c_generalization", "law2_gen"]
C_DIM = 16

THRESHOLDS_UNCOND: list[tuple[str, str, float]] = [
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

THRESHOLDS_COND_STREAM: list[tuple[str, str, float]] = [
    ("finite_fraction", "==", 1.0),
    ("feature_fid", "<=", 45.0),
    ("class_coverage", ">=", 0.90),
    ("nn_gen_ratio", ">=", 0.85),
    ("cond_color_corr", ">=", 0.70),
    ("critic_slope_med", ">=", 0.01),
]

THRESHOLDS_COND_SMALLD: list[tuple[str, str, float]] = [
    ("finite_fraction", "==", 1.0),
    ("feature_fid", "<=", 55.0),
    ("class_coverage", ">=", 0.90),
    ("nn_gen_ratio", ">=", 0.85),
    ("r_v", "<=", 0.55),
    ("cond_color_corr", ">=", 0.65),
    ("critic_slope_med", ">=", 0.01),
]

THRESHOLDS_COND_PRIMARY: list[tuple[str, str, float]] = [
    ("finite_fraction", "==", 1.0),
    ("feature_fid", "<=", 45.0),
    ("pixel_diversity_ratio", ">=", 0.75),
    ("pixel_diversity_ratio", "<=", 1.25),
    ("class_coverage", ">=", 0.90),
    ("nn_gen_ratio", ">=", 0.85),
    ("r_v", "<=", 0.45),
    ("acc_gap", "<=", 0.25),
    ("cond_color_corr", ">=", 0.70),
    ("critic_slope_med", ">=", 0.01),
]

ARM_SPECS: dict[str, dict[str, Any]] = {
    "2U_uncond_ctrl": {
        "role": "positive_control",
        "conditional": False,
        "critic_base_ch": 128,
        "finite_n": 256,
        "thresholds": THRESHOLDS_UNCOND,
    },
    "2A_cond_stream_largeD": {
        "role": "control",
        "conditional": True,
        "critic_base_ch": 128,
        "finite_n": None,
        "thresholds": THRESHOLDS_COND_STREAM,
    },
    "2B_cond_finite_smallD": {
        "role": "control",
        "conditional": True,
        "critic_base_ch": 24,
        "finite_n": 256,
        "thresholds": THRESHOLDS_COND_SMALLD,
    },
    "2C_cond_finite_largeD": {
        "role": "primary",
        "conditional": True,
        "critic_base_ch": 128,
        "finite_n": 256,
        "thresholds": THRESHOLDS_COND_PRIMARY,
    },
}


def sample_cond_continuous_rgb32(
    n: int,
    generator: torch.Generator,
    *,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw ``(x, c)`` with marginal ``x`` bit-identical to ``sample_continuous_rgb32``.

    ``c`` (shape ``[n, 16]``) is strictly continuous (zero discrete integer columns):
      - ``c[:, 0:10]``: smooth class embedding ``one_hot(cls) + 0.15 * eps``
      - ``c[:, 10:13]``: continuous foreground color ``2 * fg - 1``
      - ``c[:, 13:16]``: continuous position/scale ``(sx/0.42, sy/0.42, (scale-1.03)/0.35)``
    Unobserved background tint, 2D lighting gradients, rotation, sinusoidal texture,
    and pixel noise remain stochastic intra-fiber latents so ``P(x | c)`` is continuous.
    """
    count = int(n)
    if generator.device.type != "cpu":
        raise ValueError("sample_cond_continuous_rgb32 requires a deterministic CPU torch.Generator")
    yy, xx = _coord_grid()
    cls = torch.randint(0, NUM_CLASSES, (count,), generator=generator)
    sx = torch.empty((count, 1, 1), dtype=torch.float32).uniform_(-0.42, 0.42, generator=generator)
    sy = torch.empty((count, 1, 1), dtype=torch.float32).uniform_(-0.42, 0.42, generator=generator)
    scale = torch.empty((count, 1, 1), dtype=torch.float32).uniform_(0.68, 1.38, generator=generator)
    ang = torch.empty((count, 1, 1), dtype=torch.float32).uniform_(-0.55, 0.55, generator=generator)
    ca, sa = torch.cos(ang), torch.sin(ang)

    x0 = (xx.unsqueeze(0) - sx) / scale
    y0 = (yy.unsqueeze(0) - sy) / scale
    x = ca * x0 - sa * y0
    y = sa * x0 + ca * y0
    r = torch.sqrt(x * x + y * y + 1e-6)

    masks = torch.zeros((count, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.float32)
    for c_idx in range(NUM_CLASSES):
        sel = cls == c_idx
        if not bool(sel.any()):
            continue
        xc, yc, rc = x[sel], y[sel], r[sel]
        if c_idx == 0:
            val = torch.sigmoid((0.52 - rc) * 9.0)
        elif c_idx == 1:
            val = 0.5 + 0.5 * torch.sin(5.0 * (xc + yc))
        elif c_idx == 2:
            val = torch.sigmoid((0.36 - (yc + 0.16 * torch.sin(4.5 * xc)).abs()) * 9.0)
        elif c_idx == 3:
            val = torch.sigmoid((0.34 - xc.abs()) * 9.0)
        elif c_idx == 4:
            val = torch.sigmoid((0.20 - (rc - 0.52).abs()) * 10.0)
        elif c_idx == 5:
            val = torch.sigmoid(xc * 7.0) * torch.sigmoid(yc * 7.0)
        elif c_idx == 6:
            val = torch.sigmoid((torch.maximum(xc.abs(), yc.abs()) - 0.54) * 9.0)
        elif c_idx == 7:
            val = torch.sigmoid((0.68 - (xc.abs() + yc.abs())) * 8.0)
        elif c_idx == 8:
            val = 0.5 + 0.5 * torch.sin(5.5 * xc) * torch.sin(5.5 * yc)
        else:
            val = torch.sigmoid((0.24 - torch.minimum(xc.abs(), yc.abs())) * 10.0)
        masks[sel] = val

    fg_base = _PALETTES[cls].unsqueeze(-1).unsqueeze(-1)
    tint = torch.empty((count, 3, 1, 1), dtype=torch.float32).uniform_(-0.20, 0.20, generator=generator)
    fg = (fg_base + tint).clamp(0.04, 0.98)

    bg_base = (1.0 - fg_base) * 0.34 + 0.14
    bg_tint = torch.empty((count, 3, 1, 1), dtype=torch.float32).uniform_(-0.18, 0.18, generator=generator)
    gx = torch.empty((count, 3, 1, 1), dtype=torch.float32).uniform_(-0.28, 0.28, generator=generator)
    gy = torch.empty((count, 3, 1, 1), dtype=torch.float32).uniform_(-0.28, 0.28, generator=generator)
    bg = (bg_base + bg_tint + gx * xx.view(1, 1, 32, 32) + gy * yy.view(1, 1, 32, 32)).clamp(0.02, 0.96)

    freq = torch.empty((count, 1, 1, 1), dtype=torch.float32).uniform_(2.5, 9.5, generator=generator)
    phase = torch.empty((count, 1, 1, 1), dtype=torch.float32).uniform_(0.0, 2.0 * math.pi, generator=generator)
    tex_ang = torch.empty((count, 1, 1, 1), dtype=torch.float32).uniform_(0.0, math.pi, generator=generator)
    tex = 0.085 * torch.sin(
        freq * (torch.cos(tex_ang) * xx.view(1, 1, 32, 32) + torch.sin(tex_ang) * yy.view(1, 1, 32, 32)) + phase
    )
    noise = torch.randn((count, 3, IMAGE_SIZE, IMAGE_SIZE), generator=generator, dtype=torch.float32) * 0.035

    imgs = (bg * (1.0 - masks.unsqueeze(1)) + fg * masks.unsqueeze(1) + tex + noise).clamp(0.0, 1.0)
    imgs = imgs * 2.0 - 1.0

    # Build continuous 16D conditioning vector (consumes dedicated noise draw at end of stream)
    cls_oh = F.one_hot(cls, num_classes=NUM_CLASSES).float()
    cls_cont = cls_oh + 0.15 * torch.randn((count, NUM_CLASSES), generator=generator, dtype=torch.float32)
    fg_cont = fg.reshape(count, 3) * 2.0 - 1.0
    geom_cont = torch.cat((sx.reshape(count, 1) / 0.42, sy.reshape(count, 1) / 0.42, (scale.reshape(count, 1) - 1.03) / 0.35), dim=1)
    cond = torch.cat((cls_cont, fg_cont, geom_cont), dim=1)

    dev = torch.device(device)
    return imgs.to(dev), cond.to(dev)


class CondLeanGNResCritic32(nn.Module):
    """Wide 4D GroupNorm+SiLU ResNet projection critic ``D(x, c)`` (zero SN, zero BN).

    Identical spatial conv trunk to ``LeanGNResCritic32`` so ``_compute_critic_spatial_cap``
    equals ``1.0`` at ``base_ch=128`` and ``0.0`` at ``base_ch=24``.
    """

    def __init__(self, base_ch: int = 128, c_dim: int = C_DIM) -> None:
        super().__init__()
        c = int(base_ch)
        self.base_channels = c
        self.c_dim = int(c_dim)
        self.stem = nn.Conv2d(IMAGE_CHANNELS, c, 4, stride=2, padding=1, bias=True)
        self.b1 = LeanGNResBlock(c, c * 2)
        self.b2 = LeanGNResBlock(c * 2, c * 2)
        self.d3 = nn.Conv2d(c * 2, c * 2, 4, stride=2, padding=1, bias=True)
        self.head = nn.Linear((c * 2) * 4 * 4, 1, bias=True)
        self.cond_proj = nn.Linear(self.c_dim, c * 2, bias=False)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.b1(self.stem(x))
        h = F.avg_pool2d(h, 2)
        h = self.b2(h)
        h = F.silu(self.d3(h))
        uncond = self.head(h.flatten(1))
        h_pool = h.mean(dim=(-2, -1))
        proj = (h_pool * self.cond_proj(c)).sum(dim=-1, keepdim=True) / math.sqrt(float(self.base_channels * 2))
        return (uncond + proj).reshape(-1, 1)


def _cond_color_correlation(samples: torch.Tensor, cond: torch.Tensor) -> float:
    """Mean per-channel Pearson correlation between brightest-20% foreground RGB and ``c[:, 10:13]``.

    Using top-20% luminance pixels isolates foreground object color from the complementary
    background tint (``bg_base = (1 - fg_base) * 0.34 + 0.14``).
    """
    imgs = samples.detach().cpu().float()
    n = int(imgs.shape[0])
    fg_c = cond.detach().cpu().float()[:n, 10:13]  # [N, 3]
    flat = imgs.reshape(n, 3, -1)
    k = max(1, flat.shape[2] // 5)
    top_idx = flat.mean(dim=1).topk(k, dim=1).indices
    fg_rgb = flat.gather(2, top_idx.unsqueeze(1).expand(-1, 3, -1)).mean(dim=2)  # [N, 3]
    x = fg_rgb - fg_rgb.mean(dim=0, keepdim=True)
    y = fg_c - fg_c.mean(dim=0, keepdim=True)
    denom = (x.norm(dim=0) * y.norm(dim=0)).clamp_min(1e-8)
    return float(((x * y).sum(dim=0) / denom).mean().item())


def score_exp2_arm(
    samples: torch.Tensor,
    *,
    ref: dict[str, Any],
    tr_fn: torch.Tensor,
    te_fn: torch.Tensor,
    x_tr_probe: torch.Tensor,
    x_te_probe: torch.Tensor,
    c_tr_probe: torch.Tensor | None,
    c_te_probe: torch.Tensor | None,
    c_eval: torch.Tensor | None,
    thresholds: list[tuple[str, str, float]],
    critic: nn.Module | None = None,
    critic_logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    slope_override: float | None = None,
) -> dict[str, Any]:
    """Score one Exp 2 arm on held-out FID, NN novelty, scale-invariant ``r_v``, and cond alignment."""
    fake = samples.detach().cpu().float()
    fin_frac = float(torch.isfinite(fake).float().mean().item())
    if fin_frac < 1.0:
        metrics = {
            "finite_fraction": fin_frac,
            "feature_fid": float("inf"),
            "pixel_diversity_ratio": 0.0,
            "class_coverage": 0.0,
            "nn_gen_ratio": 0.0,
            "r_v": float("inf"),
            "acc_gap": 1.0,
            "cond_color_corr": 0.0,
            "critic_slope_med": 0.0,
        }
        return {"metrics": metrics, **evaluate_bounds(metrics, thresholds)}

    ff, _ = ref["ev"].extract(fake)
    ffn = (ff - ref["f_mu"]) / ref["f_std"]
    mu_f, cov_f = feature_moments(ffn)
    fid = float(compute_fid(ref["mu_r"], ref["cov_r"], mu_f, cov_f))
    pdr = float(compute_pixel_diversity_ratio(ref["images"], fake))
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
            np_ = min(256, int(x_tr_probe.shape[0]), int(x_te_probe.shape[0]), int(fake.shape[0]))
            with torch.no_grad():
                if c_tr_probe is not None and c_te_probe is not None and c_eval is not None:
                    d_tr = critic(x_tr_probe[:np_].to(dev), c_tr_probe[:np_].to(dev)).float().reshape(-1).cpu()
                    d_te = critic(x_te_probe[:np_].to(dev), c_te_probe[:np_].to(dev)).float().reshape(-1).cpu()
                    d_fk = critic(fake[:np_].to(dev), c_eval[:np_].to(dev)).float().reshape(-1).cpu()
                else:
                    d_tr = critic(x_tr_probe[:np_].to(dev)).float().reshape(-1).cpu()
                    d_te = critic(x_te_probe[:np_].to(dev)).float().reshape(-1).cpu()
                    d_fk = critic(fake[:np_].to(dev)).float().reshape(-1).cpu()
            slope_med = exact_critic_slope_median(
                critic,
                x_tr_probe[:np_],
                fake[:np_],
                c_a=(c_tr_probe[:np_] if c_tr_probe is not None else None),
                c_b=(c_eval[:np_] if c_eval is not None else None),
                max_samples=32,
            )
        finally:
            critic.train(was_tr)
    else:
        d_tr = d_te = d_fk = torch.zeros(16)
        slope_med = 0.0

    r_v, gap, margin, acc_tr, acc_gap = scale_invariant_rv(d_tr, d_te, d_fk)
    cond_corr = _cond_color_correlation(fake, c_eval) if c_eval is not None else 1.0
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
        "cond_color_corr": cond_corr,
        "critic_slope_med": slope_med,
    }
    return {"metrics": metrics, **evaluate_bounds(metrics, thresholds)}


def exp2_scorer_controls(seed: int = PROTOCOL_SEED) -> dict[str, Any]:
    """Oracle PASS and destructive FAIL controls (copy, memorizing, shuffled-c, dead critic, NaN)."""
    ref = build_reference()
    streams = NamedStreams(seed, device="cpu")
    g_tr = streams.generator("data", component="exp2_sc_tr", purpose="pool", device="cpu")
    g_te = streams.generator("data", component="exp2_sc_te", purpose="pool", device="cpu")
    g_ho = streams.generator("eval", component="exp2_sc_ho", purpose="oracle", device="cpu")
    x_tr, c_tr = sample_cond_continuous_rgb32(256, g_tr, device="cpu")
    x_te, c_te = sample_cond_continuous_rgb32(256, g_te, device="cpu")
    x_ho, c_ho = sample_cond_continuous_rgb32(512, g_ho, device="cpu")
    tr_fn = (ref["ev"].extract(x_tr)[0] - ref["f_mu"]) / ref["f_std"]
    te_fn = (ref["ev"].extract(x_te)[0] - ref["f_mu"]) / ref["f_std"]

    g_l = streams.generator("eval", component="exp2_sc_l", purpose="logits", device="cpu")
    healthy_l = (
        torch.randn((256,), generator=g_l) * 0.4 + 0.15,
        torch.randn((256,), generator=g_l) * 0.4 + 0.14,
        torch.randn((256,), generator=g_l) * 0.4 - 0.15,
    )
    mem_l = (
        torch.randn((256,), generator=g_l) * 0.35 + 1.5,
        torch.randn((256,), generator=g_l) * 0.35 - 1.2,
        torch.randn((256,), generator=g_l) * 0.35 - 0.8,
    )
    copied = x_tr.repeat(2, 1, 1, 1)[:512]
    c_shuf = torch.roll(c_ho, shifts=1, dims=0)
    nan_x = x_ho.clone()
    nan_x[0, 0, 0, 0] = float("nan")

    common_kw = dict(
        ref=ref,
        tr_fn=tr_fn,
        te_fn=te_fn,
        x_tr_probe=x_tr,
        x_te_probe=x_te,
        c_tr_probe=c_tr,
        c_te_probe=c_te,
        thresholds=THRESHOLDS_COND_PRIMARY,
    )
    return run_scorer_controls(
        {
            "oracle_generalizing_pass": (
                True,
                lambda: score_exp2_arm(x_ho, c_eval=c_ho, critic_logits=healthy_l, slope_override=0.35, **common_kw),
            ),
            "destructive_train_copy_fail": (
                False,
                lambda: score_exp2_arm(copied, c_eval=c_tr.repeat(2, 1)[:512], critic_logits=healthy_l, slope_override=0.35, **common_kw),
            ),
            "destructive_memorizing_critic_fail": (
                False,
                lambda: score_exp2_arm(x_ho, c_eval=c_ho, critic_logits=mem_l, slope_override=0.80, **common_kw),
            ),
            "destructive_shuffled_cond_fail": (
                False,
                lambda: score_exp2_arm(x_ho, c_eval=c_shuf, critic_logits=healthy_l, slope_override=0.35, **common_kw),
            ),
            "destructive_dead_critic_fail": (
                False,
                lambda: score_exp2_arm(x_ho, c_eval=c_ho, critic_logits=healthy_l, slope_override=0.0, **common_kw),
            ),
            "destructive_nonfinite_fail": (
                False,
                lambda: score_exp2_arm(nan_x, c_eval=c_ho, critic_logits=healthy_l, slope_override=0.35, **common_kw),
            ),
        }
    )


def _run_uncond_arm(
    arm_id: str,
    *,
    dev: torch.device,
    seed: int,
    total_steps: int,
    batch_size: int,
    eval_samples: int,
    sched: set[int],
    min_stable: int,
    recipe_name: str,
    ref: dict[str, Any],
    x_tr: torch.Tensor,
    x_te: torch.Tensor,
    tr_fn: torch.Tensor,
    te_fn: torch.Tensor,
) -> dict[str, Any]:
    ts = time.perf_counter()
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
    g_mod = RadfordBNGenerator(z_dim=64, base_channels=48)
    d_mod = LeanGNResCritic32(base_ch=128)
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
    # Passive read-only ETC observer (does not mutate state or RNG)
    rec = trainer.opt_d.record
    orig_prep = rec.prepare_step_etc
    etc_stats = {"active_steps": 0, "max_rho": 0.0, "last_active": False}

    def _obs_prep(x_real: Any) -> None:
        orig_prep(x_real)
        act = bool(getattr(rec, "_etc_active", False))
        etc_stats["last_active"] = act
        if act:
            etc_stats["active_steps"] += 1
            rho_t = getattr(rec, "_etc_eff_rho", None)
            if isinstance(rho_t, torch.Tensor):
                etc_stats["max_rho"] = max(etc_stats["max_rho"], float(rho_t.item()))

    rec.prepare_step_etc = _obs_prep  # type: ignore[method-assign]

    idx_d_rng = streams.generator("data", component=f"{arm_id}_d", purpose="idx", device="cpu")
    idx_g_rng = streams.generator("data", component=f"{arm_id}_g", purpose="idx", device="cpu")
    x_tr_dev = x_tr.to(dev)
    n_pool = int(x_tr.shape[0])
    batcher_d = EpochBatcher(n_pool, batch_size, idx_d_rng)
    batcher_g = EpochBatcher(n_pool, batch_size, idx_g_rng)
    observations: list[dict[str, Any]] = []
    last_telem: dict[str, Any] = {}

    for step_idx in range(1, total_steps + 1):
        id_d = batcher_d.next_indices()
        id_g = batcher_g.next_indices()
        trainer.step(x_tr_dev[id_d], generator_real=x_tr_dev[id_g])
        if step_idx in sched:
            was_g = trainer.G.training
            trainer.G.eval()
            with torch.no_grad():
                ev_l = streams.generator("eval", component=f"{arm_id}_s_l", purpose="lat", device=dev)
                ev_k = streams.generator("eval", component=f"{arm_id}_s_k", purpose="kn", device=dev)
                z_ev, _ = trainer.prior.sample(eval_samples, generator=ev_l, noise_generator=ev_k)
                fake_ev = trainer.G(z_ev).detach().cpu()
            trainer.G.train(was_g)
            scored = score_exp2_arm(
                fake_ev,
                ref=ref,
                tr_fn=tr_fn,
                te_fn=te_fn,
                x_tr_probe=x_tr,
                x_te_probe=x_te,
                c_tr_probe=None,
                c_te_probe=None,
                c_eval=None,
                thresholds=THRESHOLDS_UNCOND,
                critic=trainer.D,
            )
            last_telem = collect_mechanism_telemetry(
                trainer.opt_g,
                trainer.opt_d,
                t1c_monitor=t1c_mon,
                extra={
                    "has_cont_cond": False,
                    "etc_active": bool(etc_stats["last_active"]),
                    "etc_active_steps": int(etc_stats["active_steps"]),
                    "etc_max_rho": float(etc_stats["max_rho"]),
                },
            )
            observations.append({"step": step_idx, "metrics": scored["metrics"], "telemetry": last_telem})
            log_line(
                f"[exp2] arm={arm_id} step={step_idx}/{total_steps} fid={scored['metrics']['feature_fid']:.1f} "
                f"rv={scored['metrics']['r_v']:.3f} nn={scored['metrics']['nn_gen_ratio']:.3f} "
                f"pmem={last_telem['p_mem']:.3f} t1c_ot={last_telem['t1c_ot_active']}"
            )
    t1c_mon.close()
    grade = grade_sustained_observations(
        observations, THRESHOLDS_UNCOND, min_stable_checks=min_stable, total_steps=total_steps
    )
    return {
        "role": ARM_SPECS[arm_id]["role"],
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


def _run_cond_arm(
    arm_id: str,
    *,
    dev: torch.device,
    seed: int,
    total_steps: int,
    batch_size: int,
    eval_samples: int,
    sched: set[int],
    min_stable: int,
    recipe_name: str,
    ref: dict[str, Any],
    x_tr: torch.Tensor,
    c_tr: torch.Tensor,
    x_te: torch.Tensor,
    c_te: torch.Tensor,
    tr_fn: torch.Tensor,
    te_fn: torch.Tensor,
) -> dict[str, Any]:
    ts = time.perf_counter()
    spec = ARM_SPECS[arm_id]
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
    g_mod = RadfordBNGenerator(z_dim=64 + C_DIM, base_channels=48)
    d_mod = CondLeanGNResCritic32(base_ch=int(spec["critic_base_ch"]), c_dim=C_DIM)
    init_g = init_module_deterministic(g_mod, streams=streams, tag=f"{arm_id}_G", device=dev)
    init_d = init_module_deterministic(d_mod, streams=streams, tag=f"{arm_id}_D", device=dev)
    prior = make_deterministic_prior(recipe, sigma=0.25, device=dev, streams=streams, tag=arm_id)
    opt_g, opt_d = recipe.make_optimizers(g_mod, d_mod, prior)
    loss_fn = recipe.make_loss()
    prior_reg = recipe.make_prior_regularizer(prior=prior)
    pen_fn = recipe.make_critic_penalty(opt_d)
    bind_formulation_records(recipe, opt_d, loss_fn, prior_reg, generator=g_mod)
    t1c_mon = T1COTMonitor(loss_fn)
    precision = ComponentPrecisionHelper(
        recipe,
        g_mod,
        d_mod,
        device=dev,
        input_noise_generator=streams.generator("noise", component=f"{arm_id}_in", purpose="critic", device=dev),
    )
    policy = UpdatePolicy(
        recipe,
        g_mod,
        d_mod,
        prior=prior,
        generator_optimizer=opt_g,
        critic_optimizer=opt_d,
        row_semantics="conditional",
        penalty=pen_fn,
        seed=seed,
        streams={
            "latent_generator": streams.generator("prior", component=f"{arm_id}_pl", purpose="lat", device=dev),
            "penalty_generator": streams.generator("noise", component=f"{arm_id}_pp", purpose="pen", device=dev),
            "noise_generator": streams.generator("noise", component=f"{arm_id}_po", purpose="out", device=dev),
            "eval_generator": streams.generator("eval", component=f"{arm_id}_pe", purpose="ev", device=dev),
        },
    )

    d_data_rng = streams.generator("data", component=f"{arm_id}_d", purpose="batches", device="cpu")
    g_data_rng = streams.generator("data", component=f"{arm_id}_g", purpose="batches", device="cpu")
    p_d_lat = streams.generator("prior", component=f"{arm_id}_d", purpose="lat", device=dev)
    p_d_kn = streams.generator("noise", component=f"{arm_id}_d", purpose="kn", device=dev)
    p_g_lat = streams.generator("prior", component=f"{arm_id}_g", purpose="lat", device=dev)
    p_g_kn = streams.generator("noise", component=f"{arm_id}_g", purpose="kn", device=dev)

    finite_n = spec["finite_n"]
    x_tr_dev = x_tr.to(dev)
    c_tr_dev = c_tr.to(dev)
    n_pool = int(x_tr.shape[0])
    batcher_d = EpochBatcher(n_pool, batch_size, d_data_rng) if finite_n is not None else None
    batcher_g = EpochBatcher(n_pool, batch_size, g_data_rng) if finite_n is not None else None

    # Fixed held-out eval conditioning contexts (1024 or smoke eval_samples)
    ev_c_rng = streams.generator("eval", component=f"{arm_id}_ev_c", purpose="contexts", device="cpu")
    _, c_eval_full = sample_cond_continuous_rgb32(eval_samples, ev_c_rng, device="cpu")
    c_eval_full[: min(eval_samples, int(c_te.shape[0]))] = c_te[: min(eval_samples, int(c_te.shape[0]))]
    c_eval_dev = c_eval_full.to(dev)

    observations: list[dict[str, Any]] = []
    last_telem: dict[str, Any] = {}

    for step_idx in range(1, total_steps + 1):
        if finite_n is None:
            x_r_d, c_r_d = sample_cond_continuous_rgb32(batch_size, d_data_rng, device=dev)
            x_r_g, c_r_g = sample_cond_continuous_rgb32(batch_size, g_data_rng, device=dev)
        else:
            assert batcher_d is not None and batcher_g is not None
            id_d = batcher_d.next_indices()
            id_g = batcher_g.next_indices()
            x_r_d, c_r_d = x_tr_dev[id_d], c_tr_dev[id_d]
            x_r_g, c_r_g = x_tr_dev[id_g], c_tr_dev[id_g]

        noise = policy.begin_step(x_r_d, game_record=pen_fn.regularizer.record, execution_limit=total_steps)
        precision.set_input_noise_std(noise.input_sigma)
        g_mod.eval()
        d_mod.train()
        with torch.no_grad():
            z_d, _ = prior.sample(batch_size, generator=p_d_lat, noise_generator=p_d_kn)
            policy.observe_support(z_d)
            x_f_d = g_mod(torch.cat((z_d, c_r_d), dim=-1))
        policy.observe_critic_pair(x_r_d, x_f_d)
        opt_d.zero_grad(set_to_none=True)
        # NOTE: NO manual rec.prepare_step_etc() call (strict recipe ownership; #7 item 2).
        d_real = precision.call_critic(x_r_d, c_r_d)
        d_fake = precision.call_critic(x_f_d, c_r_d)
        dl = loss_fn.d_loss(d_real, d_fake)
        with streams.fork("noise", component=f"{arm_id}_pen", purpose="critic", device=dev):
            pen = pen_fn(precision.critic_wrapper, x_r_d, x_f_d, c_r_d)
        policy.before_critic_backward()
        (dl + pen).backward()
        opt_d.step()
        policy.after_critic_step()

        with critic_g_step_mode(d_mod, restore_training=False):
            g_mod.train()
            z_g, idx_g = prior.sample(batch_size, generator=p_g_lat, noise_generator=p_g_kn)
            policy.observe_sampled_rows(idx_g)
            x_f_g = precision.call_generator(g_mod, torch.cat((z_g, c_r_g), dim=-1), in_training_step=True)
            if hasattr(opt_g, "bind_origin_sample"):
                opt_g.bind_origin_sample(x_f_g)
            d_fake_g = precision.call_critic(x_f_g, c_r_g)
            d_real_g = precision.call_critic(x_r_g, c_r_g).detach()
            gl = loss_fn.g_loss(d_fake_g, d_real_g)
            pl = recipe.prior_regularization(prior.z, regularizer=prior_reg, prior=prior)
            opt_g.zero_grad(set_to_none=True)
            policy.before_generator_backward()
            if recipe.constraint_geometry_mode != "none":
                constraint_geometry_backward(gl + pl, opt_g, (gl,))
            else:
                (gl + pl).backward()
            policy.after_generator_backward(loss_gan=gl.detach(), loss_critic=dl.detach())
            opt_g.step()
            policy.after_generator_step()
        policy.finish_step()

        if step_idx in sched:
            was_g = g_mod.training
            g_mod.eval()
            chunks = []
            with torch.no_grad():
                ev_l = streams.generator("eval", component=f"{arm_id}_s_l", purpose="lat", device=dev)
                ev_k = streams.generator("eval", component=f"{arm_id}_s_k", purpose="kn", device=dev)
                for off in range(0, eval_samples, 128):
                    n_c = min(128, eval_samples - off)
                    z_ev, _ = prior.sample(n_c, generator=ev_l, noise_generator=ev_k)
                    c_ev = c_eval_dev[off : off + n_c]
                    chunks.append(g_mod(torch.cat((z_ev, c_ev), dim=-1)).detach().cpu())
            fake_ev = torch.cat(chunks, dim=0)
            g_mod.train(was_g)

            scored = score_exp2_arm(
                fake_ev,
                ref=ref,
                tr_fn=tr_fn,
                te_fn=te_fn,
                x_tr_probe=x_tr,
                x_te_probe=x_te,
                c_tr_probe=c_tr,
                c_te_probe=c_te,
                c_eval=c_eval_full,
                thresholds=spec["thresholds"],
                critic=d_mod,
            )
            last_telem = collect_mechanism_telemetry(
                opt_g,
                opt_d,
                t1c_monitor=t1c_mon,
                extra={"has_cont_cond": True, "finite_n": finite_n, "critic_base_ch": int(spec["critic_base_ch"])},
            )
            observations.append({"step": step_idx, "metrics": scored["metrics"], "telemetry": last_telem})
            log_line(
                f"[exp2] arm={arm_id} step={step_idx}/{total_steps} fid={scored['metrics']['feature_fid']:.1f} "
                f"rv={scored['metrics']['r_v']:.3f} nn={scored['metrics']['nn_gen_ratio']:.3f} "
                f"corr={scored['metrics']['cond_color_corr']:.3f} pmem={last_telem['p_mem']:.3f} "
                f"m_init={last_telem['margin_initialized']} scap={last_telem['spatial_cap']:.2f}"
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
        "precision": precision.receipt(),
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
    """Run Exp 2 (4-arm continuous-conditioned finite-sample memorization isolation)."""
    _ = out_dir
    t0 = time.perf_counter()
    dev = resolve_device(device)
    selected = list(ARM_SPECS.keys()) if not arms else [a for a in arms if a in ARM_SPECS]
    if not selected:
        raise ValueError(f"no valid Exp 2 arms in {arms!r}; valid={list(ARM_SPECS)}")

    total_steps = 4 if smoke else 1600
    batch_size = 8 if smoke else 64
    num_obs = 2 if smoke else 16
    min_stable = 1 if smoke else 3
    eval_samples = 32 if smoke else 1024
    sched = set(eval_schedule(total_steps, num_obs))

    with deterministic_scope(seed=seed, device=dev):
        scorer_ctrl = exp2_scorer_controls(seed=seed)
        if not scorer_ctrl["all_matched"]:
            raise RuntimeError(f"Exp 2 scorer controls failed: {scorer_ctrl}")
        ref = build_reference()
        pool_streams = NamedStreams(seed, device="cpu")
        x_tr, c_tr = sample_cond_continuous_rgb32(
            256, pool_streams.generator("data", component="exp2_pool", purpose="train", device="cpu"), device="cpu"
        )
        x_te, c_te = sample_cond_continuous_rgb32(
            256, pool_streams.generator("data", component="exp2_pool", purpose="test", device="cpu"), device="cpu"
        )
        tr_fn = (ref["ev"].extract(x_tr)[0] - ref["f_mu"]) / ref["f_std"]
        te_fn = (ref["ev"].extract(x_te)[0] - ref["f_mu"]) / ref["f_std"]

        arm_results: dict[str, Any] = {}
        for arm_id in selected:
            if ARM_SPECS[arm_id]["conditional"]:
                arm_results[arm_id] = _run_cond_arm(
                    arm_id,
                    dev=dev,
                    seed=seed,
                    total_steps=total_steps,
                    batch_size=batch_size,
                    eval_samples=eval_samples,
                    sched=sched,
                    min_stable=min_stable,
                    recipe_name=recipe_name,
                    ref=ref,
                    x_tr=x_tr,
                    c_tr=c_tr,
                    x_te=x_te,
                    c_te=c_te,
                    tr_fn=tr_fn,
                    te_fn=te_fn,
                )
            else:
                arm_results[arm_id] = _run_uncond_arm(
                    arm_id,
                    dev=dev,
                    seed=seed,
                    total_steps=total_steps,
                    batch_size=batch_size,
                    eval_samples=eval_samples,
                    sched=sched,
                    min_stable=min_stable,
                    recipe_name=recipe_name,
                    ref=ref,
                    x_tr=x_tr,
                    x_te=x_te,
                    tr_fn=tr_fn,
                    te_fn=te_fn,
                )

    prim_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] == "primary"}
    ctrl_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] in ("positive_control", "control")}
    if smoke:
        v_status = "SMOKE_OK"
        v_summary = f"smoke complete ({len(arm_results)} arms)"
    else:
        controls_ok = all(o == OUTCOME_PASS for o in ctrl_out.values()) if ctrl_out else True
        c_arm = arm_results.get("2C_cond_finite_largeD")
        if not controls_ok:
            v_status = "INCONCLUSIVE_CONTROL_FAIL"
            v_summary = f"Control arm failed: {ctrl_out}"
        elif c_arm is not None and c_arm["outcome"] == OUTCOME_FAIL:
            v_status = "CONFIRMED_FAIL"
            v_summary = (
                f"2C FAILED ({c_arm['failed_bounds']}); "
                f"rv={c_arm['final_metrics']['r_v']:.3f}, nn={c_arm['final_metrics']['nn_gen_ratio']:.3f}, "
                f"p_mem={c_arm['telemetry']['p_mem']:.3f}"
            )
        elif c_arm is not None and c_arm["outcome"] == OUTCOME_PASS:
            v_status = "FALSIFIED"
            v_summary = (
                f"2C PASSED (rv={c_arm['final_metrics']['r_v']:.3f}, fid={c_arm['final_metrics']['feature_fid']:.1f}) "
                f"despite p_mem={c_arm['telemetry']['p_mem']:.3f}"
            )
        else:
            v_status = "SMOKE_OK"
            v_summary = f"subset complete: {prim_out}"

    rec_sample, _ = make_stock_unified_v20(
        z_dim=64, num_particles=128, batch_size=batch_size, total_steps=total_steps, recipe_name=recipe_name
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
        },
    }
