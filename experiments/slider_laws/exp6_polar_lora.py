"""Exp 6: Law 4.1b / 4.3 Polar Express tall LoRA ``(2048, 16)`` vs ``3x3`` Conv2d critic.

Strictly UNCONDITIONED across ALL arms (``GANTrainer``, ``D(x)``, ``has_cont_cond=False``,
full ``critic_penalty`` + ``prior_regularizer`` + secant trust) under unmodified stock
``unified_v20`` (``lr=0.014, d_lr_mult=1.5``), with preflight assertion
``compute_spatial_contrast_confidence < 0.05`` and runtime ``t1c_ot_active == False``:

  - ``6C_balanced_ctrl`` (Positive Control): balanced ``ConvTranspose2d`` generator vs
    ``_PlainConv3x3Critic(in=32, base=32)``.
  - ``6A_tall_lora_orth`` (Primary): PR #748 exact tall LoRA ``16 -> 16 -> 2048``
    (``up.weight (2048, 16)``), pure ``deterministic_orthogonal_``.
  - ``6A_tall_lora_zero`` (Diagnostic Cohort): declared zero-init ``up.weight = 0`` cohort of 6A.
  - ``6B_bottleneck_lora_orth`` (Primary): unconditioned frozen orthogonal lift
    ``h_0 = L_frozen(z) in R^{2048}`` feeding trainable ``down (16, 2048) -> up (2048, 16)``
    (testing ``_dense_metrics`` ``sqrt(max(1.0, r/c))`` overdrive on wide ``W_down``).
  - ``6B_bottleneck_lora_zero`` (Diagnostic Cohort): declared zero-init ``up.weight = 0`` cohort of 6B.
  - ``6D_diag_unif_01x`` (Diagnostic Cohort): uniform ``lr=0.0014, d_lr_mult=1.5`` on 6A.
  - ``6D_diag_decoup_16x`` (Diagnostic Cohort): decoupled ``lr=0.0014, d_lr_mult=16.0`` on 6A.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import time
from typing import Any, Sequence

import torch
from torch import nn

from experiments.forge.rng import NamedStreams
from experiments.slider_laws.common import (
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
)
from particlegan import GANTrainer
from particlegan._unified_v20.obs_metric import compute_spatial_contrast_confidence

EXPERIMENT_ID = "exp6_polar_lora"
TITLE = "Exp 6: Polar Express Tall LoRA (2048,16) vs 3x3 Conv2d Critic"
LAWS = ["law4_bn_conv", "law4_game"]

CHANNELS = 32
SPATIAL = 8
OUT_DIM = CHANNELS * SPATIAL * SPATIAL  # 2048
Z_DIM = 16
RANK = 16
NUM_MODES = 4
INTRA_DIM = 12  # Total intrinsic subspace dim = 4 + 12 = 16 == RANK (zero architectural impossibility!)
BATCH_SIZE = 16

THRESHOLDS: list[tuple[str, str, float]] = [
    ("finite_fraction", "==", 1.0),
    ("modes_covered", "==", float(NUM_MODES)),
    ("mode_hq", ">=", 0.85),
    ("mass_tv", "<=", 0.15),
    ("rel_mean_err", "<=", 0.15),
    ("rel_rms_ratio", ">=", 0.80),
    ("rel_rms_ratio", "<=", 1.25),
    ("critic_slope_med", ">=", 0.01),
    ("abs_ema_margin", "<=", 4.0),
    ("conv_rel_move", ">=", 0.05),
    ("t1c_ot_active_flag", "==", 0.0),
]

ARM_SPECS: dict[str, dict[str, Any]] = {
    "6C_balanced_ctrl": {
        "role": "positive_control",
        "arch": "balanced_convt",
        "zero_init_up": False,
        "diagnostic_overrides": None,
    },
    "6A_tall_lora_orth": {
        "role": "primary",
        "arch": "tall_lora",
        "zero_init_up": False,
        "diagnostic_overrides": None,
    },
    "6A_tall_lora_zero": {
        "role": "diagnostic",
        "arch": "tall_lora",
        "zero_init_up": True,
        "diagnostic_overrides": None,
    },
    "6B_bottleneck_lora_orth": {
        "role": "primary",
        "arch": "bottleneck_lora",
        "zero_init_up": False,
        "diagnostic_overrides": None,
    },
    "6B_bottleneck_lora_zero": {
        "role": "diagnostic",
        "arch": "bottleneck_lora",
        "zero_init_up": True,
        "diagnostic_overrides": None,
    },
    "6D_diag_unif_01x": {
        "role": "diagnostic",
        "arch": "tall_lora",
        "zero_init_up": True,
        "diagnostic_overrides": {"lr": 0.0014, "d_lr_mult": 1.5},
    },
    "6D_diag_decoup_16x": {
        "role": "diagnostic",
        "arch": "tall_lora",
        "zero_init_up": True,
        "diagnostic_overrides": {"lr": 0.0014, "d_lr_mult": 16.0},
    },
}


# ---------------------------------------------------------------------------
# Diffuse 4-mode spatial feature law (guaranteed low_contrast_spatial < 0.05)
# ---------------------------------------------------------------------------


class _DiffuseSpatial4ModeLaw:
    """4-mode diffuse spatial distribution on ``[32, 8, 8]`` living in a smooth 16D subspace.

    - ``U[0:4]``: 4 orthonormal smooth spatial-channel mode templates (``A_mode`` amplitude).
    - ``U[4:16]``: 12 orthonormal smooth spatial-channel continuous intra-mode spread templates
      (``sigma_intra = 0.45 * A_mode``), plus ``sigma_mode = 0.08 * A_mode`` along ``U[0:4]``.
    - Guaranteed ``med_nn / med_all ~= 0.84 >> 0.50`` and ``q_lo / med_nn ~= 0.74 >> 0.25`` so
      ``compute_spatial_contrast_confidence(x) == 0.0 < 0.05`` (``t1c`` OT strictly OFF).
    - Lives strictly in a 16D smooth spatial subspace so rank-16 LoRA generators (6A/6B) and
      balanced ``ConvTranspose2d`` (6C) are equally capable of exact representation.
    """

    def __init__(self, *, streams: NamedStreams, device: torch.device) -> None:
        self.channels = CHANNELS
        self.spatial = SPATIAL
        self.out_dim = OUT_DIM
        self.a_mode = math.sqrt(float(OUT_DIM)) * 0.25  # 11.3137
        self.sigma_mode = 0.08 * self.a_mode
        self.sigma_intra = 0.45 * self.a_mode
        total_energy = (self.a_mode ** 2) * (1.0 + NUM_MODES * (0.08 ** 2) + INTRA_DIM * (0.45 ** 2))
        self.target_coord_rms = math.sqrt(total_energy / float(OUT_DIM))

        # Construct 16 smooth low-frequency spatial-channel templates and QR-orthonormalize.
        g = streams.generator("init", component="exp6_spatial_basis", purpose="templates", device="cpu")
        ys = torch.linspace(0.0, math.pi, self.spatial)
        xs = torch.linspace(0.0, math.pi, self.spatial)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        spatial_waves = [
            torch.ones_like(yy),
            torch.cos(xx),
            torch.cos(yy),
            torch.cos(xx) * torch.cos(yy),
            torch.cos(2.0 * xx),
            torch.cos(2.0 * yy),
            torch.sin(xx),
            torch.sin(yy),
        ]
        raw_templates: list[torch.Tensor] = []
        for idx in range(NUM_MODES + INTRA_DIM):
            ch_w = torch.randn((self.channels, 1, 1), generator=g)
            # Emphasize distinct channel blocks for the 4 mode templates so 3x3 Conv + GAP reads them cleanly.
            if idx < NUM_MODES:
                block = torch.zeros((self.channels, 1, 1))
                b_size = self.channels // NUM_MODES
                block[idx * b_size : (idx + 1) * b_size] = 1.0
                ch_w = block + 0.15 * ch_w
                sp = 0.70 * spatial_waves[0] + 0.30 * spatial_waves[(idx % 3) + 1]
            else:
                sp = spatial_waves[idx % len(spatial_waves)] + 0.25 * spatial_waves[(idx + 3) % len(spatial_waves)]
            tpl = (ch_w * sp.unsqueeze(0)).reshape(-1)
            raw_templates.append(tpl)
        mat = torch.stack(raw_templates, dim=1)  # [2048, 16]
        q, _ = torch.linalg.qr(mat)  # [2048, 16] orthonormal columns
        self.basis = q.T.contiguous().to(device=device, dtype=torch.float32)  # [16, 2048]
        self.mode_basis = self.basis[:NUM_MODES]  # [4, 2048]
        self.intra_basis = self.basis[NUM_MODES:]  # [12, 2048]
        self.mode_centers = self.a_mode * self.mode_basis  # [4, 2048]

    @torch.no_grad()
    def sample(self, n: int, rng: torch.Generator, *, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        mode_ids = torch.randint(0, NUM_MODES, (int(n),), generator=rng, device=device)
        eps_m = torch.randn((int(n), NUM_MODES), generator=rng, device=device, dtype=torch.float32) * self.sigma_mode
        eps_i = torch.randn((int(n), INTRA_DIM), generator=rng, device=device, dtype=torch.float32) * self.sigma_intra
        flat = self.mode_centers[mode_ids] + eps_m @ self.mode_basis + eps_i @ self.intra_basis
        return flat.reshape(int(n), self.channels, self.spatial, self.spatial), mode_ids


def preflight_spatial_contrast(law: _DiffuseSpatial4ModeLaw, *, seed: int = PROTOCOL_SEED) -> dict[str, Any]:
    """Preflight asserting ``compute_spatial_contrast_confidence < 0.05`` across random ``B=16`` batches."""
    rng = torch.Generator(device="cpu").manual_seed(int(seed) + 6060)
    kappas: list[float] = []
    for _ in range(8):
        x_b, _ = law.sample(BATCH_SIZE, rng, device=torch.device("cpu"))
        kappas.append(float(compute_spatial_contrast_confidence(x_b)))
    max_k = max(kappas)
    return {
        "passed": bool(max_k < 0.05),
        "max_spatial_contrast_confidence": float(max_k),
        "mean_spatial_contrast_confidence": float(sum(kappas) / len(kappas)),
        "threshold": 0.05,
        "batch_size": BATCH_SIZE,
    }


# ---------------------------------------------------------------------------
# Generators & Critic
# ---------------------------------------------------------------------------


class _BalancedConvTGenerator(nn.Module):
    """Balanced ``ConvTranspose2d`` positive-control generator ``z -> [32, 8, 8]``."""

    def __init__(self, z_dim: int = Z_DIM, channels: int = CHANNELS) -> None:
        super().__init__()
        self.fc = nn.Linear(int(z_dim), 64 * 2 * 2)
        self.net = nn.Sequential(
            nn.SiLU(),
            nn.ConvTranspose2d(64, 48, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(48, int(channels), kernel_size=4, stride=2, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(self.fc(z).reshape(z.shape[0], 64, 2, 2))


class _TallLoRASpatialGenerator(nn.Module):
    """PR #748 exact tall LoRA spatial generator: ``down (16, 16) -> up (2048, 16)``."""

    def __init__(self, z_dim: int = Z_DIM, rank: int = RANK, channels: int = CHANNELS, spatial: int = SPATIAL) -> None:
        super().__init__()
        self.channels = int(channels)
        self.spatial = int(spatial)
        self.out_dim = self.channels * self.spatial * self.spatial
        self.down = nn.Linear(int(z_dim), int(rank), bias=False)
        self.up = nn.Linear(int(rank), self.out_dim, bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(z)).reshape(z.shape[0], self.channels, self.spatial, self.spatial)


class _BottleneckLoRASpatialGenerator(nn.Module):
    """Unconditioned frozen orthogonal lift ``R^16 -> R^2048`` + trainable ``2048 -> 16 -> 2048`` LoRA."""

    def __init__(
        self,
        z_dim: int = Z_DIM,
        rank: int = RANK,
        channels: int = CHANNELS,
        spatial: int = SPATIAL,
        *,
        lift_seed: int = 6061,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.spatial = int(spatial)
        self.out_dim = self.channels * self.spatial * self.spatial
        g = torch.Generator(device="cpu").manual_seed(int(lift_seed))
        q, _ = torch.linalg.qr(torch.randn((self.out_dim, int(z_dim)), generator=g))
        # Scale by sqrt(out_dim / z_dim) so unit-coord-RMS z maps to unit-coord-RMS h_0 in R^{2048}.
        lift = q[:, : int(z_dim)].T.contiguous() * math.sqrt(float(self.out_dim) / float(z_dim))
        self.register_buffer("lift_frozen", lift)
        self.down = nn.Linear(self.out_dim, int(rank), bias=False)
        self.up = nn.Linear(int(rank), self.out_dim, bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h0 = z @ self.lift_frozen.to(dtype=z.dtype)
        return self.up(self.down(h0)).reshape(z.shape[0], self.channels, self.spatial, self.spatial)


class _PlainConv3x3Critic(nn.Module):
    """Norm-less 3-layer ``3x3`` Conv2d critic matching PR #748 ``_PlainConv3x3Critic``."""

    def __init__(self, in_channels: int = CHANNELS, base_channels: int = 32) -> None:
        super().__init__()
        self.conv0 = nn.Conv2d(int(in_channels), int(base_channels), kernel_size=3, stride=1, padding=1)
        self.conv1 = nn.Conv2d(int(base_channels), int(base_channels) * 2, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(int(base_channels) * 2, int(base_channels) * 2, kernel_size=3, stride=2, padding=1)
        self.act = nn.LeakyReLU(0.2)
        self.head = nn.Linear(int(base_channels) * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.conv0(x))
        h = self.act(self.conv1(h))
        h = self.act(self.conv2(h))
        return self.head(h.mean(dim=(-2, -1)))


# ---------------------------------------------------------------------------
# Scorer & scorer controls
# ---------------------------------------------------------------------------


def score_spatial_4mode(
    samples: torch.Tensor,
    law: _DiffuseSpatial4ModeLaw,
    *,
    critic_slope_med: float,
    ema_margin: float,
    conv_rel_move: float,
    t1c_ot_active: bool,
) -> dict[str, Any]:
    """Problem-only scorer for Exp 6 diffuse 4-mode ``[32, 8, 8]`` spatial feature recovery."""
    s = samples.detach().cpu().float()
    fin_frac = float(torch.isfinite(s).float().mean().item())
    if fin_frac < 1.0:
        metrics = {
            "finite_fraction": fin_frac,
            "modes_covered": 0.0,
            "mode_hq": 0.0,
            "mass_tv": 1.0,
            "rel_mean_err": float("inf"),
            "rel_rms_ratio": float("inf"),
            "critic_slope_med": float(critic_slope_med),
            "abs_ema_margin": abs(float(ema_margin)),
            "conv_rel_move": float(conv_rel_move),
            "t1c_ot_active_flag": 1.0 if t1c_ot_active else 0.0,
        }
        return {"metrics": metrics, **evaluate_bounds(metrics, THRESHOLDS)}

    flat = s.reshape(s.shape[0], -1)
    n = int(flat.shape[0])
    mode_basis = law.mode_basis.detach().cpu().float()
    mode_centers = law.mode_centers.detach().cpu().float()
    proj4 = flat @ mode_basis.T  # [N, 4]
    centers4 = torch.eye(NUM_MODES, dtype=torch.float32) * float(law.a_mode)
    dists = torch.cdist(proj4, centers4)  # [N, 4]
    min_d, assign = dists.min(dim=1)
    hq_rad = 0.45 * float(law.a_mode)
    hq_mask = min_d <= hq_rad
    mode_hq = float(hq_mask.float().mean().item())

    min_count = max(1, int(0.05 * n / NUM_MODES))
    modes_covered = 0
    freqs = torch.zeros(NUM_MODES, dtype=torch.float32)
    mean_errs: list[float] = []
    for k in range(NUM_MODES):
        k_mask = assign == k
        k_hq = int((k_mask & hq_mask).sum().item())
        if k_hq >= min_count:
            modes_covered += 1
        cnt = int(k_mask.sum().item())
        freqs[k] = float(cnt) / float(max(1, n))
        if cnt > 0:
            emp_mu = flat[k_mask].mean(dim=0)
            err_k = float((emp_mu - mode_centers[k]).norm().item() / max(float(mode_centers[k].norm().item()), 1e-8))
            mean_errs.append(err_k)
        else:
            mean_errs.append(1.0)

    mass_tv = float(0.5 * (freqs - (1.0 / float(NUM_MODES))).abs().sum().item())
    rel_mean_err = float(sum(mean_errs) / len(mean_errs))
    gen_rms = float(flat.pow(2).mean().sqrt().item())
    rel_rms_ratio = gen_rms / max(float(law.target_coord_rms), 1e-8)

    metrics = {
        "finite_fraction": fin_frac,
        "modes_covered": float(modes_covered),
        "mode_hq": float(mode_hq),
        "mass_tv": float(mass_tv),
        "rel_mean_err": float(rel_mean_err),
        "rel_rms_ratio": float(rel_rms_ratio),
        "critic_slope_med": float(critic_slope_med),
        "abs_ema_margin": abs(float(ema_margin)),
        "conv_rel_move": float(conv_rel_move),
        "t1c_ot_active_flag": 1.0 if t1c_ot_active else 0.0,
    }
    return {"metrics": metrics, **evaluate_bounds(metrics, THRESHOLDS)}


def exp6_scorer_controls(seed: int = PROTOCOL_SEED) -> dict[str, Any]:
    """Oracle PASS and destructive FAIL sanity checks for Exp 6's scorer."""
    streams = NamedStreams(seed, device="cpu")
    dev = torch.device("cpu")
    law = _DiffuseSpatial4ModeLaw(streams=streams, device=dev)
    rng = streams.generator("eval", component="exp6_scorer_ctrl", purpose="samples", device="cpu")
    oracle_x, _ = law.sample(1024, rng, device=dev)
    # Single-mode collapse (all samples from mode 0)
    collapsed = oracle_x.clone()
    eps_i = torch.randn((1024, INTRA_DIM), generator=rng) * law.sigma_intra
    collapsed = (law.mode_centers[0:1] + eps_i @ law.intra_basis).reshape(1024, CHANNELS, SPATIAL, SPATIAL)
    rand_x = torch.randn((1024, CHANNELS, SPATIAL, SPATIAL), generator=rng) * law.target_coord_rms
    zero_x = torch.zeros_like(oracle_x)
    nan_x = oracle_x.clone()
    nan_x[0, 0, 0, 0] = float("nan")

    return run_scorer_controls(
        {
            "oracle_4mode_pass": (
                True,
                lambda: score_spatial_4mode(
                    oracle_x, law, critic_slope_med=0.30, ema_margin=0.4, conv_rel_move=0.25, t1c_ot_active=False
                ),
            ),
            "destructive_mode_collapse_fail": (
                False,
                lambda: score_spatial_4mode(
                    collapsed, law, critic_slope_med=0.30, ema_margin=0.4, conv_rel_move=0.25, t1c_ot_active=False
                ),
            ),
            "destructive_random_noise_fail": (
                False,
                lambda: score_spatial_4mode(
                    rand_x, law, critic_slope_med=0.30, ema_margin=0.4, conv_rel_move=0.25, t1c_ot_active=False
                ),
            ),
            "destructive_zero_output_fail": (
                False,
                lambda: score_spatial_4mode(
                    zero_x, law, critic_slope_med=0.30, ema_margin=0.4, conv_rel_move=0.25, t1c_ot_active=False
                ),
            ),
            "destructive_sleeping_critic_fail": (
                False,
                lambda: score_spatial_4mode(
                    oracle_x, law, critic_slope_med=0.30, ema_margin=0.4, conv_rel_move=0.01, t1c_ot_active=False
                ),
            ),
            "destructive_t1c_ot_fallback_fail": (
                False,
                lambda: score_spatial_4mode(
                    oracle_x, law, critic_slope_med=0.30, ema_margin=0.4, conv_rel_move=0.25, t1c_ot_active=True
                ),
            ),
            "destructive_nonfinite_fail": (
                False,
                lambda: score_spatial_4mode(
                    nan_x, law, critic_slope_med=0.30, ema_margin=0.4, conv_rel_move=0.25, t1c_ot_active=False
                ),
            ),
        }
    )


# ---------------------------------------------------------------------------
# Checkpointable fixture
# ---------------------------------------------------------------------------


def _build_generator(arch: str, *, seed: int) -> nn.Module:
    if arch == "balanced_convt":
        return _BalancedConvTGenerator(z_dim=Z_DIM, channels=CHANNELS)
    if arch == "tall_lora":
        return _TallLoRASpatialGenerator(z_dim=Z_DIM, rank=RANK, channels=CHANNELS, spatial=SPATIAL)
    if arch == "bottleneck_lora":
        return _BottleneckLoRASpatialGenerator(
            z_dim=Z_DIM, rank=RANK, channels=CHANNELS, spatial=SPATIAL, lift_seed=int(seed) + 6061
        )
    raise ValueError(f"unknown Exp 6 generator arch: {arch!r}")


def _generator_primary_matrix(gen: nn.Module) -> torch.Tensor:
    if hasattr(gen, "up") and isinstance(gen.up, nn.Linear):
        return gen.up.weight
    if hasattr(gen, "fc") and isinstance(gen.fc, nn.Linear):
        return gen.fc.weight
    return next(p for p in gen.parameters() if p.ndim >= 2)


class Exp6ArmFixture:
    """Checkpointable strictly-unconditioned ``GANTrainer`` fixture for one Exp 6 arm."""

    def __init__(
        self,
        arm_id: str,
        *,
        device: torch.device,
        seed: int = PROTOCOL_SEED,
        total_steps: int = 1000,
        recipe_name: str = "unified_v20",
    ) -> None:
        self.arm_id = arm_id
        self.spec = dict(ARM_SPECS[arm_id])
        self.device = device
        self.seed = int(seed)
        self.total_steps = int(total_steps)
        self.arch = str(self.spec["arch"])
        self.zero_init_up = bool(self.spec["zero_init_up"])

        self.streams = NamedStreams(self.seed, device=self.device)
        self.law = _DiffuseSpatial4ModeLaw(streams=self.streams, device=self.device)
        self.recipe, self.is_diag = make_stock_unified_v20(
            z_dim=Z_DIM,
            num_particles=64,
            batch_size=BATCH_SIZE,
            total_steps=self.total_steps,
            prior_kind="mog",
            standardize=False,
            recipe_name=recipe_name,
            diagnostic_overrides=self.spec.get("diagnostic_overrides"),
        )
        self.G = _build_generator(self.arch, seed=self.seed)
        self.D = _PlainConv3x3Critic(in_channels=CHANNELS, base_channels=32)
        self.init_g = init_module_deterministic(
            self.G,
            streams=self.streams,
            tag=f"{arm_id}_G",
            device=self.device,
            zero_init_param_names=("up.weight",) if self.zero_init_up else (),
        )
        self.init_d = init_module_deterministic(
            self.D, streams=self.streams, tag=f"{arm_id}_D", device=self.device
        )
        self.prior = make_deterministic_prior(
            self.recipe, sigma=0.25, device=self.device, streams=self.streams, tag=arm_id
        )
        self.trainer = GANTrainer(
            self.recipe,
            self.G,
            self.D,
            prior=self.prior,
            seed=self.seed,
            latent_generator=self.streams.generator("prior", component=f"{arm_id}_tr", purpose="latent", device=self.device),
            penalty_generator=self.streams.generator("noise", component=f"{arm_id}_tr", purpose="penalty", device=self.device),
            noise_generator=self.streams.generator("noise", component=f"{arm_id}_tr", purpose="output", device=self.device),
            input_noise_generator=self.streams.generator("noise", component=f"{arm_id}_tr", purpose="input", device=self.device),
            prior_noise_generator=self.streams.generator("noise", component=f"{arm_id}_tr", purpose="kernel", device=self.device),
            eval_generator=self.streams.generator("eval", component=f"{arm_id}_tr", purpose="eval", device=self.device),
            serve_after_step=False,
        )
        self.t1c_monitor = T1COTMonitor(self.trainer.loss)

        # Frozen initial conv weights for conv_rel_move & step-1 spectral step ratios
        self.conv_init = {
            "conv0": self.D.conv0.weight.detach().clone(),
            "conv1": self.D.conv1.weight.detach().clone(),
            "conv2": self.D.conv2.weight.detach().clone(),
        }
        self.g_primary_init = _generator_primary_matrix(self.G).detach().clone()
        self.g_down_init = (
            self.G.down.weight.detach().clone() if hasattr(self.G, "down") and isinstance(self.G.down, nn.Linear) else None
        )

        # Fixed probes for realized functional displacement ratio (||Delta y_G||_RMS / coord_scale vs |Delta D|)
        probe_rng = self.streams.generator("eval", component=f"{arm_id}_probe", purpose="fixed", device=self.device)
        self.z_probe = torch.randn((32, Z_DIM), generator=probe_rng, device=self.device, dtype=torch.float32)
        self.x_probe, _ = self.law.sample(32, probe_rng, device=self.device)

        self.completed_steps = 0
        self.step1_spectral_metrics: dict[str, float] = {}
        self.step1_func_metrics: dict[str, float] = {}
        self.func_disp_ratios: list[float] = []
        self.dy_g_rels: list[float] = []
        self.dd_rmss: list[float] = []

    def _conv_rel_move(self) -> float:
        moves = [
            float((w.detach() - w0).norm().item() / max(float(w0.norm().item()), 1e-8))
            for w, w0 in (
                (self.D.conv0.weight, self.conv_init["conv0"]),
                (self.D.conv1.weight, self.conv_init["conv1"]),
                (self.D.conv2.weight, self.conv_init["conv2"]),
            )
        ]
        return float(sum(moves) / len(moves))

    @torch.no_grad()
    def _probe_outputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        was_g, was_d = self.G.training, self.D.training
        self.G.eval()
        self.D.eval()
        try:
            y = self.G(self.z_probe).detach().float()
            d = self.D(self.x_probe).detach().float()
            return y, d
        finally:
            self.G.train(was_g)
            self.D.train(was_d)

    def step(self, *, measure_displacement: bool = False) -> dict[str, float]:
        d_rng = self.streams.generator("data", component=f"{self.arm_id}_d", purpose="batches", device=self.device)
        real, _ = self.law.sample(BATCH_SIZE, d_rng, device=self.device)
        is_first = self.completed_steps == 0
        do_probe = bool(is_first or measure_displacement)
        y_pre = d_pre = None
        if do_probe:
            y_pre, d_pre = self._probe_outputs()

        res = self.trainer.step(real)
        self.completed_steps = int(self.trainer.completed_steps)

        if is_first:
            with torch.no_grad():
                dw_g = _generator_primary_matrix(self.G).detach() - self.g_primary_init
                dw_g_mat = dw_g.reshape(dw_g.shape[0], -1).float()
                g_spec = float(torch.linalg.matrix_norm(dw_g_mat, ord=2).item())
                dw_c0 = (self.D.conv0.weight.detach() - self.conv_init["conv0"]).reshape(32, -1).float()
                dw_c1 = (self.D.conv1.weight.detach() - self.conv_init["conv1"]).reshape(64, -1).float()
                c0_spec = float(torch.linalg.matrix_norm(dw_c0, ord=2).item())
                c1_spec = float(torch.linalg.matrix_norm(dw_c1, ord=2).item())
                down_spec = 0.0
                if self.g_down_init is not None and hasattr(self.G, "down"):
                    dw_down = (self.G.down.weight.detach() - self.g_down_init).float()
                    down_spec = float(torch.linalg.matrix_norm(dw_down, ord=2).item())
                self.step1_spectral_metrics = {
                    "step1_g_primary_spec": g_spec,
                    "step1_g_down_spec": down_spec,
                    "step1_d_conv0_ar1_spec": c0_spec,
                    "step1_d_conv1_ar2_spec": c1_spec,
                    "step1_spectral_ratio_g_over_d_ar2": float(g_spec / max(c1_spec, 1e-12)),
                    "step1_spectral_ratio_g_over_d_ar1": float(g_spec / max(c0_spec, 1e-12)),
                }

        if do_probe and y_pre is not None and d_pre is not None:
            y_post, d_post = self._probe_outputs()
            dy_g_rel = float((y_post - y_pre).pow(2).mean().sqrt().item() / max(float(self.law.target_coord_rms), 1e-8))
            dd_rms = float((d_post - d_pre).pow(2).mean().sqrt().item())
            ratio = float(dy_g_rel / max(dd_rms, 1e-8)) if (math.isfinite(dy_g_rel) and math.isfinite(dd_rms)) else float("inf")
            self.dy_g_rels.append(dy_g_rel)
            self.dd_rmss.append(dd_rms)
            self.func_disp_ratios.append(ratio)
            if is_first:
                self.step1_func_metrics = {
                    "step1_dy_g_rel_rms": dy_g_rel,
                    "step1_dd_logit_rms": dd_rms,
                    "step1_func_disp_ratio_g_over_d": ratio,
                }

        return {
            "d_loss": float(res["loss_d"].item()),
            "g_loss": float(res["loss_g"].item()),
            "penalty": float(res["penalty"].item()),
        }

    @torch.no_grad()
    def evaluate(self, *, eval_samples: int = 1024) -> tuple[dict[str, Any], dict[str, Any]]:
        eval_rng = self.streams.generator("eval", component=f"{self.arm_id}_eval", purpose="samples", device=self.device)
        was_g = self.G.training
        self.G.eval()
        try:
            eval_k = self.streams.generator("eval", component=f"{self.arm_id}_eval_k", purpose="kernel", device=self.device)
            z_ev, _ = self.prior.sample(int(eval_samples), generator=eval_rng, noise_generator=eval_k)
            fake_ev = self.G(z_ev)
        finally:
            self.G.train(was_g)

        real_ev, _ = self.law.sample(min(64, int(eval_samples)), eval_rng, device=self.device)
        slope_med = exact_critic_slope_median(self.D, real_ev, fake_ev[: real_ev.shape[0]], max_samples=32)
        rec = getattr(self.trainer.opt_d, "record", None)
        ema_margin = float(getattr(rec, "ema_margin", 0.0)) if rec is not None else 0.0
        conv_move = self._conv_rel_move()
        t1c_active = bool(self.t1c_monitor.calls > 0)

        scored = score_spatial_4mode(
            fake_ev,
            self.law,
            critic_slope_med=slope_med,
            ema_margin=ema_margin,
            conv_rel_move=conv_move,
            t1c_ot_active=t1c_active,
        )
        finite_ratios = sorted(r for r in self.func_disp_ratios if math.isfinite(r))
        med_func_ratio = (
            float(finite_ratios[len(finite_ratios) // 2]) if finite_ratios else float("inf")
        )
        telem = collect_mechanism_telemetry(
            self.trainer.opt_g,
            self.trainer.opt_d,
            t1c_monitor=self.t1c_monitor,
            extra={
                "has_cont_cond": False,
                "arch": self.arch,
                "zero_init_up": self.zero_init_up,
                "is_diagnostic_cohort": bool(self.is_diag or self.spec["role"] == "diagnostic"),
                "conv_rel_move": float(conv_move),
                "critic_slope_med": float(slope_med),
                "median_func_disp_ratio_g_over_d": med_func_ratio,
                "last_dy_g_rel_rms": float(self.dy_g_rels[-1]) if self.dy_g_rels else 0.0,
                "last_dd_logit_rms": float(self.dd_rmss[-1]) if self.dd_rmss else 0.0,
                **self.step1_spectral_metrics,
                **self.step1_func_metrics,
            },
        )
        return scored, telem

    def state_dict(self) -> dict[str, Any]:
        return deepcopy(
            {
                "arm_id": self.arm_id,
                "completed_steps": self.completed_steps,
                "trainer": self.trainer.state_dict(),
                "streams": self.streams.state_dict(),
                "step1_spectral_metrics": self.step1_spectral_metrics,
                "step1_func_metrics": self.step1_func_metrics,
                "func_disp_ratios": self.func_disp_ratios,
                "dy_g_rels": self.dy_g_rels,
                "dd_rmss": self.dd_rmss,
            }
        )

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.completed_steps = int(state["completed_steps"])
        self.trainer.load_state_dict(state["trainer"])
        self.streams.load_state_dict(state["streams"])
        self.step1_spectral_metrics = dict(state["step1_spectral_metrics"])
        self.step1_func_metrics = dict(state["step1_func_metrics"])
        self.func_disp_ratios = list(state["func_disp_ratios"])
        self.dy_g_rels = list(state["dy_g_rels"])
        self.dd_rmss = list(state["dd_rmss"])

    def comparable_tensors(self) -> dict[str, torch.Tensor]:
        return {
            "g_primary": _generator_primary_matrix(self.G),
            "d_conv1": self.D.conv1.weight,
            "prior_z": self.prior.z,
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_experiment(
    *,
    device: str = "cpu",
    seed: int = PROTOCOL_SEED,
    smoke: bool = False,
    recipe_name: str = "unified_v20",
    arms: Sequence[str] | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Exp 6 (all 7 arms or subset) and return structured receipt."""
    _ = out_dir
    t0 = time.perf_counter()
    dev = resolve_device(device)
    selected = list(ARM_SPECS.keys()) if not arms else [a for a in arms if a in ARM_SPECS]
    if not selected:
        raise ValueError(f"no valid Exp 6 arms in {arms!r}; valid={list(ARM_SPECS)}")

    total_steps = 16 if smoke else 1000
    num_obs = 4 if smoke else 20
    min_stable = 2 if smoke else 5
    eval_samples = 64 if smoke else 1024
    sched = set(eval_schedule(total_steps, num_obs))

    with deterministic_scope(seed=seed, device=dev):
        # Mandatory preflight: verify pure adversarial regime (spatial_contrast_confidence < 0.05)
        pre_streams = NamedStreams(seed, device="cpu")
        pre_law = _DiffuseSpatial4ModeLaw(streams=pre_streams, device=torch.device("cpu"))
        preflight = preflight_spatial_contrast(pre_law, seed=seed)
        if not preflight["passed"]:
            raise RuntimeError(f"Exp 6 spatial contrast preflight failed: {preflight}")

        scorer_ctrl = exp6_scorer_controls(seed=seed)
        if not scorer_ctrl["all_matched"]:
            raise RuntimeError(f"Exp 6 scorer controls failed: {scorer_ctrl}")

        arm_results: dict[str, Any] = {}
        cohort_info: dict[str, Any] | None = None

        for arm_id in selected:
            ts = time.perf_counter()
            fix = Exp6ArmFixture(arm_id, device=dev, seed=seed, total_steps=total_steps, recipe_name=recipe_name)
            if cohort_info is None:
                cohort_info = runtime_cohort(dev, fix.recipe)
            observations: list[dict[str, Any]] = []
            last_telem: dict[str, Any] = {}
            for step_idx in range(1, total_steps + 1):
                is_eval_step = step_idx in sched
                fix.step(measure_displacement=is_eval_step)
                if is_eval_step:
                    scored, telem = fix.evaluate(eval_samples=eval_samples)
                    last_telem = telem
                    observations.append(
                        {
                            "step": step_idx,
                            "metrics": scored["metrics"],
                            "telemetry": telem,
                        }
                    )
                    log_line(
                        f"[exp6] arm={arm_id} step={step_idx}/{total_steps} "
                        f"modes={int(scored['metrics']['modes_covered'])}/4 "
                        f"hq={scored['metrics']['mode_hq']:.3f} "
                        f"merr={scored['metrics']['rel_mean_err']:.3f} "
                        f"rms={scored['metrics']['rel_rms_ratio']:.2f} "
                        f"spec_r={telem.get('step1_spectral_ratio_g_over_d_ar2', 0.0):.1f}x "
                        f"func_r={telem.get('median_func_disp_ratio_g_over_d', 0.0):.2f}x "
                        f"t1c_ot={telem.get('t1c_ot_active')}"
                    )
            fix.t1c_monitor.close()
            grade = grade_sustained_observations(
                observations, THRESHOLDS, min_stable_checks=min_stable, total_steps=total_steps
            )
            prec_receipt = {
                "requested_training_precision": str(fix.recipe.training_precision),
                "effective_precision": cohort_info["effective_precision_cohort"],
                "trainer_owner": "particlegan.GANTrainer",
            }
            arm_results[arm_id] = {
                "role": fix.spec["role"],
                "is_diagnostic_cohort": bool(fix.is_diag or fix.spec["role"] == "diagnostic"),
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
                "recipe": fix.recipe.to_dict(),
                "init_info": {"G": fix.init_g, "D": fix.init_d},
                "precision": prec_receipt,
                "elapsed_seconds": round(time.perf_counter() - ts, 3),
            }

    prim_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] == "primary"}
    ctrl_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] in ("positive_control", "control")}
    diag_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] == "diagnostic"}

    def _suite_verdict(ctrl_keys: Sequence[str], prim_keys: Sequence[str]) -> str:
        s_prim = {k: arm_results[k]["outcome"] for k in prim_keys if k in arm_results}
        if not s_prim:
            return "SKIPPED"
        s_ctrl = {k: arm_results[k]["outcome"] for k in ctrl_keys if k in arm_results}
        if s_ctrl and not all(o == OUTCOME_PASS for o in s_ctrl.values()):
            return "INCONCLUSIVE_CONTROL_FAIL"
        if any(o == OUTCOME_FAIL for o in s_prim.values()):
            return "CONFIRMED_FAIL"
        return "FALSIFIED"

    sub_verdicts = {
        "6A_tall_orth": _suite_verdict(["6C_balanced_ctrl"], ["6A_tall_lora_orth"]),
        "6B_bottleneck_orth": _suite_verdict(["6C_balanced_ctrl"], ["6B_bottleneck_lora_orth"]),
    }

    if smoke:
        v_status = "SMOKE_OK"
        v_summary = f"smoke complete ({len(arm_results)} arms); preflight_kappa={preflight['max_spatial_contrast_confidence']:.4f}"
    else:
        active_subs = [v for v in sub_verdicts.values() if v != "SKIPPED"]
        if any(v == "CONFIRMED_FAIL" for v in active_subs):
            v_status = "CONFIRMED_FAIL"
        elif any(v == "INCONCLUSIVE_CONTROL_FAIL" for v in active_subs):
            v_status = "INCONCLUSIVE_CONTROL_FAIL"
        elif active_subs and all(v == "FALSIFIED" for v in active_subs):
            v_status = "FALSIFIED"
        else:
            v_status = "SMOKE_OK"
        v_summary = f"sub={sub_verdicts}; primary={prim_out}; controls={ctrl_out}; diag={diag_out}"

    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "title": TITLE,
        "laws": LAWS,
        "seed": int(seed),
        "smoke": bool(smoke),
        "recipe_name": str(recipe_name),
        "cohort": cohort_info or runtime_cohort(dev),
        "preflight": preflight,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "scorer_controls": scorer_ctrl,
        "arms": arm_results,
        "verdict": {
            "status": v_status,
            "summary": v_summary,
            "sub_verdicts": sub_verdicts,
            "primary_outcomes": prim_out,
            "control_outcomes": ctrl_out,
            "diagnostic_outcomes": diag_out,
        },
    }
