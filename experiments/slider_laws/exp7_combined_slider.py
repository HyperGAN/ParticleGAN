"""Exp 7: Combined slider-network-shape integration stress test (all 6 PR #748 properties).

Tests the simultaneous co-occurrence of all six slider-adapter properties under unmodified
stock ``unified_v20`` (catching antagonistic interactions once individual Gaps 1–6 are fixed):
  - Spatial feature shape ``[32, 8, 8]`` (``d_c = d_x = 2048``).
  - Deterministic target ``y = c + delta(c)`` (``SNR = 13.7x``, ``Var(y | c) == 0``).
  - Finite training set ``N = 64``, held-out ``N_test = 128`` unseen contexts, ``B = 2``.
  - Hook-injected LoRA bottleneck ``(2048 -> 16 -> 2048)`` with ``z`` injected on frozen backbone.
  - ``MoGParticlePrior(P=16, z_dim=4, sigma=0.25)``.
  - Wide norm-less ``3x3`` ``Conv2d`` conditional critic ``D(x, c)`` (``spatial_cap = 1.0``).

Arms:
  - ``7_ctrl_well_posed`` (Positive Control): same ``[32, 8, 8]`` edit task & wide ``3x3`` Conv2d
    critic in residual mode (``y = delta(c)``), streaming ``N = inf``, ``B = 16``, balanced
    direct-called spatial generator (verifies task + critic pass cleanly under stock ``unified_v20``).
  - ``7_combined_zero_init`` (Primary, declared zero-init ``up.weight = 0``): full combined
    slider shape with standard LoRA zero-init terminal projection.
  - ``7_combined_orth`` (Primary, pure ``deterministic_orthogonal_``): full combined slider
    shape without zero-init ``up.weight``.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import time
from typing import Any, Sequence

import torch
from torch import nn
import torch.nn.functional as F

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
    UpdatePolicy,
    bind_formulation_records,
    critic_g_step_mode,
)
from particlegan.optim.constraint_geometry import constraint_geometry_backward

EXPERIMENT_ID = "exp7_combined_slider"
TITLE = "Exp 7: Combined Slider-Network-Shape Integration Stress Test"
LAWS = [
    "principle_a_gauge",
    "law2_gen",
    "law3_cond_fiber",
    "law4_narrow_trust",
    "law4_bn_conv",
    "law4_game",
]

CHANNELS = 32
SPATIAL = 8
DIM = CHANNELS * SPATIAL * SPATIAL  # 2048
Z_DIM = 4
RANK = 16
SNR_RATIO = 13.7
N_TRAIN = 64
N_TEST = 128

THRESHOLDS: list[tuple[str, str, float]] = [
    ("finite_fraction", "==", 1.0),
    ("rel_delta_l2_err", "<=", 0.25),
    ("delta_cos", ">=", 0.94),
    ("r_v", "<=", 0.45),
    ("acc_gap", "<=", 0.25),
    ("spurious_z_spread_ratio", "<=", 0.10),
    ("orth_z_spread_ratio", "<=", 0.08),
    ("overshoot_frac", "<=", 0.05),
    ("critic_slope_med", ">=", 0.01),
    ("min_step_scale_while_err_ge_0.40", ">=", 0.50),
]

ARM_SPECS: dict[str, dict[str, Any]] = {
    "7_ctrl_well_posed": {
        "role": "positive_control",
        "mode": "residual",
        "finite_n": None,
        "batch_size": 16,
        "hook_injected": False,
        "zero_init_up": False,
    },
    "7_combined_zero_init": {
        "role": "primary",
        "mode": "direct",
        "finite_n": N_TRAIN,
        "batch_size": 2,
        "hook_injected": True,
        "zero_init_up": True,
    },
    "7_combined_orth": {
        "role": "primary",
        "mode": "direct",
        "finite_n": N_TRAIN,
        "batch_size": 2,
        "hook_injected": True,
        "zero_init_up": False,
    },
}


# ---------------------------------------------------------------------------
# Spatial deterministic carrier + edit data law (SNR = 13.7x, Var(y|c) == 0)
# ---------------------------------------------------------------------------


class _SpatialSliderDataLaw:
    """Smooth ``[32, 8, 8]`` carrier ``c`` and deterministic nonlinear edit ``delta(c)`` at ``SNR=13.7x``."""

    def __init__(self, *, streams: NamedStreams, device: torch.device) -> None:
        self.channels = CHANNELS
        self.spatial = SPATIAL
        self.dim = DIM
        self.alpha_snr = math.sqrt(2.0) / float(SNR_RATIO)
        g = streams.generator("init", component="exp7_slider_law", purpose="teacher", device="cpu")
        # Smooth low-frequency spatial-channel 12D basis so both rank-16 LoRA and balanced Conv encoder-decoder
        # represent delta(c) cleanly and 3x3 Conv2d critics read strong spatial structure.
        ys = torch.linspace(0.0, math.pi, self.spatial)
        xs = torch.linspace(0.0, math.pi, self.spatial)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        waves = [
            torch.ones_like(yy),
            torch.cos(xx),
            torch.cos(yy),
            torch.cos(xx) * torch.cos(yy),
            torch.sin(xx),
            torch.sin(yy),
        ]
        in_cols, out_cols = [], []
        for idx in range(12):
            w_in = torch.randn((self.channels, 1, 1), generator=g) * waves[idx % len(waves)].unsqueeze(0)
            w_out = torch.randn((self.channels, 1, 1), generator=g) * waves[(idx + 2) % len(waves)].unsqueeze(0)
            in_cols.append(w_in.reshape(-1))
            out_cols.append(w_out.reshape(-1))
        q_in, _ = torch.linalg.qr(torch.stack(in_cols, dim=1))
        q_out, _ = torch.linalg.qr(torch.stack(out_cols, dim=1))
        w_mid, _ = torch.linalg.qr(torch.randn((12, 12), generator=g))
        bias = torch.randn((1, 12), generator=g) * 0.25
        self.v_in = q_in[:, :12].to(device=device, dtype=torch.float32)  # [2048, 12]
        self.w_mid = w_mid.to(device=device, dtype=torch.float32)  # [12, 12]
        self.bias = bias.to(device=device, dtype=torch.float32)  # [1, 12]
        self.v_out = q_out[:, :12].T.contiguous().to(device=device, dtype=torch.float32)  # [12, 2048]

    @torch.no_grad()
    def delta_of(self, c: torch.Tensor) -> torch.Tensor:
        flat = c.reshape(c.shape[0], self.dim)
        h = torch.tanh(flat @ self.v_in) @ self.w_mid + self.bias
        raw = h @ self.v_out
        rms = raw.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        delta_flat = (raw / rms) * self.alpha_snr
        return delta_flat.reshape(c.shape[0], self.channels, self.spatial, self.spatial)

    @torch.no_grad()
    def sample_pairs(
        self, n: int, rng: torch.Generator, *, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw_c = torch.randn((int(n), self.channels, self.spatial, self.spatial), generator=rng, device=device)
        # Light spatial smoothing so Conv2d critics read coherent spatial structure, normalized to unit coord RMS.
        smooth_c = F.avg_pool2d(raw_c, kernel_size=3, stride=1, padding=1)
        rms = smooth_c.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)
        c = smooth_c / rms
        return c, self.delta_of(c)


# ---------------------------------------------------------------------------
# Models: Hook-injected LoRA bottleneck, Balanced control G, Wide 3x3 Cond Critic
# ---------------------------------------------------------------------------


class _HookLoRABottleneckAdapter(nn.Module):
    """Trainable ``2048 -> 16 -> 2048`` LoRA bottleneck adapter whose ``forward()`` is bypassed by host hooks."""

    def __init__(self, dim: int = DIM, rank: int = RANK, z_dim: int = Z_DIM, out_scale: float = 1.0) -> None:
        super().__init__()
        self.dim = int(dim)
        self.rank = int(rank)
        self.z_dim = int(z_dim)
        self.out_scale = float(out_scale)
        self.down = nn.Linear(self.dim, self.rank, bias=False)
        self.mid1 = nn.Linear(self.rank + self.z_dim, 32)
        self.mid2 = nn.Linear(32, self.rank)
        self.up = nn.Linear(self.rank, self.dim, bias=False)
        self._current_z: torch.Tensor | None = None

    def compute_delta(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        b = h.shape[0]
        flat = h.reshape(b, self.dim)
        bottleneck = self.down(flat)
        u = self.mid2(F.silu(self.mid1(torch.cat((bottleneck, z), dim=-1))))
        delta_flat = self.up(u) * self.out_scale
        return delta_flat.reshape(h.shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - bypassed in hook-injected host
        raise RuntimeError("_HookLoRABottleneckAdapter.forward() is intentionally bypassed by frozen backbone hook")


class _FrozenSliderBackbone(nn.Module):
    """Frozen orthogonal ``1x1`` spatial backbone whose ``base`` layer invokes the hook-injected LoRA adapter."""

    def __init__(self, channels: int = CHANNELS, *, seed: int = 7070) -> None:
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        q, _ = torch.linalg.qr(torch.randn((int(channels), int(channels)), generator=g))
        self.base = nn.Conv2d(int(channels), int(channels), kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(int(channels), int(channels), kernel_size=1, bias=False)
        with torch.no_grad():
            self.base.weight.copy_(q.reshape(channels, channels, 1, 1))
            self.out_proj.weight.copy_(q.T.contiguous().reshape(channels, channels, 1, 1))
        for p in self.parameters():
            p.requires_grad_(False)
        self._hook_handle: Any = None

    def attach_adapter(self, adapter: _HookLoRABottleneckAdapter) -> None:
        def _hook(_mod: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
            z = adapter._current_z
            if z is None:
                raise RuntimeError("adapter._current_z must be set before calling frozen backbone")
            return output + adapter.compute_delta(output, z)

        self._hook_handle = self.base.register_forward_hook(_hook)

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.base(c))


class _BalancedSpatialCondGenerator(nn.Module):
    """Balanced direct-called spatial encoder-decoder (full 8x8 global RF, aspect ratios <= 2)."""

    def __init__(self, channels: int = CHANNELS, z_dim: int = Z_DIM, out_scale: float = 1.0) -> None:
        super().__init__()
        self.channels = int(channels)
        self.z_dim = int(z_dim)
        self.out_scale = float(out_scale)
        self.enc = nn.Sequential(
            nn.Conv2d(self.channels + self.z_dim, 64, kernel_size=3, stride=2, padding=1),  # 4x4
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 2x2
            nn.SiLU(),
        )
        self.mid = nn.Sequential(
            nn.Linear(64 * 2 * 2, 128),
            nn.SiLU(),
            nn.Linear(128, 64 * 2 * 2),
            nn.SiLU(),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1),  # 4x4
            nn.SiLU(),
            nn.ConvTranspose2d(64, self.channels, kernel_size=4, stride=2, padding=1),  # 8x8
        )

    def forward(self, cz_map: torch.Tensor) -> torch.Tensor:
        h = self.enc(cz_map)
        h = self.mid(h.reshape(h.shape[0], -1)).reshape(h.shape)
        return self.dec(h) * self.out_scale


class _WideNormlessCondConv3x3Critic(nn.Module):
    """Wide norm-less ``3x3`` Conv2d conditional critic ``D(x, c)`` with ``spatial_cap == 1.0``."""

    def __init__(self, channels: int = CHANNELS, base_channels: int = 128) -> None:
        super().__init__()
        c = int(base_channels)
        self.conv0 = nn.Conv2d(int(channels) * 2, c, kernel_size=3, stride=1, padding=1)
        self.conv1 = nn.Conv2d(c, c, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(c, c, kernel_size=3, stride=2, padding=1)
        self.act = nn.LeakyReLU(0.2)
        self.head = nn.Linear(c, 1)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.act(self.conv0(torch.cat((x, c), dim=1)))
        h = self.act(self.conv1(h))
        h = self.act(self.conv2(h))
        return self.head(h.mean(dim=(-2, -1)))


# ---------------------------------------------------------------------------
# Scorer & scorer controls
# ---------------------------------------------------------------------------


def score_combined_slider(
    pred_deltas: torch.Tensor,
    true_deltas: torch.Tensor,
    *,
    d_tr: torch.Tensor,
    d_te: torch.Tensor,
    d_fk: torch.Tensor,
    overshoot_frac: float,
    critic_slope_med: float,
    min_step_scale_while_unconv: float,
) -> dict[str, Any]:
    """Score Exp 7 held-out conditional edit recovery, memorization, ``z``-split, trust & lockdown."""
    p = pred_deltas.detach().cpu().float()  # [N_c, N_z, C, H, W]
    t = true_deltas.detach().cpu().float()  # [N_c, C, H, W]
    fin_frac = float(torch.isfinite(p).float().mean().item())
    r_v, _, _, _, acc_gap = scale_invariant_rv(d_tr, d_te, d_fk)
    if fin_frac < 1.0:
        metrics = {
            "finite_fraction": fin_frac,
            "rel_delta_l2_err": float("inf"),
            "delta_cos": -1.0,
            "r_v": float(r_v),
            "acc_gap": float(acc_gap),
            "spurious_z_spread_ratio": float("inf"),
            "orth_z_spread_ratio": float("inf"),
            "overshoot_frac": float(overshoot_frac),
            "critic_slope_med": float(critic_slope_med),
            "min_step_scale_while_err_ge_0.40": float(min_step_scale_while_unconv),
        }
        return {"metrics": metrics, **evaluate_bounds(metrics, THRESHOLDS)}

    n_c, n_z = int(p.shape[0]), int(p.shape[1])
    p_flat = p.reshape(n_c, n_z, -1)
    t_flat = t.reshape(n_c, -1)
    p_mean = p_flat.mean(dim=1)  # [N_c, D]
    t_exp = t_flat.unsqueeze(1).expand_as(p_flat)
    rel_err = float((p_flat - t_exp).norm().item() / max(float(t_exp.norm().item()), 1e-8))
    mean_pred_rel_err = float((p_mean - t_flat).norm().item() / max(float(t_flat.norm().item()), 1e-8))
    delta_cos = float(F.cosine_similarity(p_flat, t_exp, dim=-1).mean().item())

    spread_ratios: list[float] = []
    orth_ratios: list[float] = []
    for i in range(n_c):
        centered = p_flat[i] - p_mean[i : i + 1]
        td = t_flat[i : i + 1]
        t_rms = max(float(td.pow(2).mean().sqrt().item()), 1e-8)
        z_rms = float(centered.pow(2).mean().sqrt().item())
        u_true = td / td.norm().clamp_min(1e-8)
        proj = (centered @ u_true.T) * u_true
        orth_rms = float((centered - proj).pow(2).mean().sqrt().item())
        spread_ratios.append(z_rms / t_rms)
        orth_ratios.append(orth_rms / t_rms)

    metrics = {
        "finite_fraction": fin_frac,
        "rel_delta_l2_err": float(rel_err),
        "mean_pred_rel_delta_l2_err": float(mean_pred_rel_err),
        "delta_cos": float(delta_cos),
        "r_v": float(r_v),
        "acc_gap": float(acc_gap),
        "spurious_z_spread_ratio": float(sum(spread_ratios) / max(1, len(spread_ratios))),
        "orth_z_spread_ratio": float(sum(orth_ratios) / max(1, len(orth_ratios))),
        "overshoot_frac": float(overshoot_frac),
        "critic_slope_med": float(critic_slope_med),
        "min_step_scale_while_err_ge_0.40": float(min_step_scale_while_unconv),
    }
    return {"metrics": metrics, **evaluate_bounds(metrics, THRESHOLDS)}


def exp7_scorer_controls(seed: int = PROTOCOL_SEED) -> dict[str, Any]:
    """Oracle PASS and destructive FAIL sanity checks for Exp 7's combined scorer."""
    streams = NamedStreams(seed, device="cpu")
    dev = torch.device("cpu")
    law = _SpatialSliderDataLaw(streams=streams, device=dev)
    rng = streams.generator("eval", component="exp7_scorer_ctrl", purpose="samples", device="cpu")
    _, true_d = law.sample_pairs(16, rng, device=dev)
    oracle_p = true_d.unsqueeze(1).expand(16, 16, CHANNELS, SPATIAL, SPATIAL).clone()
    d_good_tr = torch.full((32,), 0.4) + 0.1 * torch.randn((32,), generator=rng)
    d_good_te = torch.full((32,), 0.35) + 0.1 * torch.randn((32,), generator=rng)
    d_good_fk = torch.full((32,), -0.4) + 0.1 * torch.randn((32,), generator=rng)
    # Memorized critic logits (train >> test ~= fake)
    d_mem_tr = torch.full((32,), 2.0)
    d_mem_te = torch.full((32,), -0.5)
    d_mem_fk = torch.full((32,), -0.5)

    # Bipolar z-split
    orth_noise = torch.randn((16, 1, CHANNELS, SPATIAL, SPATIAL), generator=rng)
    orth_noise = orth_noise / orth_noise.pow(2).mean(dim=(2, 3, 4), keepdim=True).sqrt().clamp_min(1e-8)
    signs = torch.where(torch.arange(16) < 8, 1.0, -1.0).reshape(1, 16, 1, 1, 1)
    split_p = oracle_p + (0.30 * law.alpha_snr) * signs * orth_noise
    nan_p = oracle_p.clone()
    nan_p[0, 0, 0, 0, 0] = float("nan")

    return run_scorer_controls(
        {
            "oracle_combined_pass": (
                True,
                lambda: score_combined_slider(
                    oracle_p,
                    true_d,
                    d_tr=d_good_tr,
                    d_te=d_good_te,
                    d_fk=d_good_fk,
                    overshoot_frac=0.0,
                    critic_slope_med=0.30,
                    min_step_scale_while_unconv=1.0,
                ),
            ),
            "destructive_zero_edit_fail": (
                False,
                lambda: score_combined_slider(
                    torch.zeros_like(oracle_p),
                    true_d,
                    d_tr=d_good_tr,
                    d_te=d_good_te,
                    d_fk=d_good_fk,
                    overshoot_frac=0.0,
                    critic_slope_med=0.30,
                    min_step_scale_while_unconv=1.0,
                ),
            ),
            "destructive_memorized_rv_fail": (
                False,
                lambda: score_combined_slider(
                    oracle_p,
                    true_d,
                    d_tr=d_mem_tr,
                    d_te=d_mem_te,
                    d_fk=d_mem_fk,
                    overshoot_frac=0.0,
                    critic_slope_med=0.30,
                    min_step_scale_while_unconv=1.0,
                ),
            ),
            "destructive_bipolar_split_fail": (
                False,
                lambda: score_combined_slider(
                    split_p,
                    true_d,
                    d_tr=d_good_tr,
                    d_te=d_good_te,
                    d_fk=d_good_fk,
                    overshoot_frac=0.0,
                    critic_slope_med=0.30,
                    min_step_scale_while_unconv=1.0,
                ),
            ),
            "destructive_overshoot_fail": (
                False,
                lambda: score_combined_slider(
                    oracle_p,
                    true_d,
                    d_tr=d_good_tr,
                    d_te=d_good_te,
                    d_fk=d_good_fk,
                    overshoot_frac=0.25,
                    critic_slope_med=0.30,
                    min_step_scale_while_unconv=1.0,
                ),
            ),
            "destructive_lockdown_fail": (
                False,
                lambda: score_combined_slider(
                    oracle_p,
                    true_d,
                    d_tr=d_good_tr,
                    d_te=d_good_te,
                    d_fk=d_good_fk,
                    overshoot_frac=0.0,
                    critic_slope_med=0.30,
                    min_step_scale_while_unconv=0.15,
                ),
            ),
            "destructive_nonfinite_fail": (
                False,
                lambda: score_combined_slider(
                    nan_p,
                    true_d,
                    d_tr=d_good_tr,
                    d_te=d_good_te,
                    d_fk=d_good_fk,
                    overshoot_frac=0.0,
                    critic_slope_med=0.30,
                    min_step_scale_while_unconv=1.0,
                ),
            ),
        }
    )


# ---------------------------------------------------------------------------
# Checkpointable fixture
# ---------------------------------------------------------------------------


class Exp7ArmFixture:
    """Checkpointable public-components training fixture for one Exp 7 arm."""

    def __init__(
        self,
        arm_id: str,
        *,
        device: torch.device,
        seed: int = PROTOCOL_SEED,
        total_steps: int = 1200,
        recipe_name: str = "unified_v20",
        n_test: int = N_TEST,
    ) -> None:
        self.arm_id = arm_id
        self.spec = dict(ARM_SPECS[arm_id])
        self.device = device
        self.seed = int(seed)
        self.total_steps = int(total_steps)
        self.mode = str(self.spec["mode"])
        self.finite_n: int | None = self.spec["finite_n"]
        self.batch_size = int(self.spec["batch_size"])
        self.hook_injected = bool(self.spec["hook_injected"])
        self.zero_init_up = bool(self.spec["zero_init_up"])

        self.streams = NamedStreams(self.seed, device=self.device)
        self.law = _SpatialSliderDataLaw(streams=self.streams, device=self.device)
        self.recipe, self.is_diag = make_stock_unified_v20(
            z_dim=Z_DIM,
            num_particles=16,
            batch_size=self.batch_size,
            total_steps=self.total_steps,
            prior_kind="mog",
            standardize=False,
            recipe_name=recipe_name,
        )

        self.backbone: _FrozenSliderBackbone | None = None
        if self.hook_injected:
            self.backbone = _FrozenSliderBackbone(channels=CHANNELS, seed=self.seed + 7070).to(device=self.device)
            out_scale = 1.0 if self.zero_init_up else self.law.alpha_snr
            self.G: nn.Module = _HookLoRABottleneckAdapter(dim=DIM, rank=RANK, z_dim=Z_DIM, out_scale=out_scale)
            self.init_g = init_module_deterministic(
                self.G,
                streams=self.streams,
                tag=f"{arm_id}_G",
                device=self.device,
                zero_init_param_names=("up.weight",) if self.zero_init_up else (),
            )
            self.backbone.attach_adapter(self.G)
        else:
            self.G = _BalancedSpatialCondGenerator(channels=CHANNELS, z_dim=Z_DIM, out_scale=self.law.alpha_snr)
            self.init_g = init_module_deterministic(self.G, streams=self.streams, tag=f"{arm_id}_G", device=self.device)

        self.D = _WideNormlessCondConv3x3Critic(channels=CHANNELS, base_channels=128)
        self.init_d = init_module_deterministic(self.D, streams=self.streams, tag=f"{arm_id}_D", device=self.device)
        self.prior = make_deterministic_prior(
            self.recipe, sigma=0.25, device=self.device, streams=self.streams, tag=arm_id
        )
        self.opt_g, self.opt_d = self.recipe.make_optimizers(self.G, self.D, self.prior)
        self.loss_fn = self.recipe.make_loss()
        self.prior_reg = self.recipe.make_prior_regularizer(prior=self.prior)
        self.pen_fn = self.recipe.make_critic_penalty(self.opt_d)
        bind_formulation_records(self.recipe, self.opt_d, self.loss_fn, self.prior_reg, generator=self.G)
        self.t1c_monitor = T1COTMonitor(self.loss_fn)
        self.precision = ComponentPrecisionHelper(
            self.recipe,
            self.G,
            self.D,
            device=self.device,
            input_noise_generator=self.streams.generator("noise", component=f"{arm_id}_input", purpose="critic"),
        )
        self.policy = UpdatePolicy(
            self.recipe,
            self.G,
            self.D,
            prior=self.prior,
            generator_optimizer=self.opt_g,
            critic_optimizer=self.opt_d,
            row_semantics="conditional",
            penalty=self.pen_fn,
            seed=self.seed,
            streams={
                "latent_generator": self.streams.generator("prior", component=f"{arm_id}_pol", purpose="latent"),
                "penalty_generator": self.streams.generator("noise", component=f"{arm_id}_pol", purpose="penalty"),
                "noise_generator": self.streams.generator("noise", component=f"{arm_id}_pol", purpose="output"),
                "eval_generator": self.streams.generator("eval", component=f"{arm_id}_pol", purpose="eval"),
            },
        )

        # Fixed finite training pool (when finite_n is set) and fixed held-out test panel
        pool_rng = self.streams.generator("init", component=f"{arm_id}_pool", purpose="data", device=self.device)
        if self.finite_n is not None:
            self.c_train_pool, self.delta_train_pool = self.law.sample_pairs(self.finite_n, pool_rng, device=self.device)
            self.batcher_d: EpochBatcher | None = EpochBatcher(
                self.finite_n,
                self.batch_size,
                self.streams.generator("data", component=f"{arm_id}_d_epoch", purpose="perm", device="cpu"),
            )
            self.batcher_g: EpochBatcher | None = EpochBatcher(
                self.finite_n,
                self.batch_size,
                self.streams.generator("data", component=f"{arm_id}_g_epoch", purpose="perm", device="cpu"),
            )
        else:
            self.c_train_pool, self.delta_train_pool = self.law.sample_pairs(N_TRAIN, pool_rng, device=self.device)
            self.batcher_d = None
            self.batcher_g = None
        eval_rng = self.streams.generator("eval", component=f"{arm_id}_test", purpose="contexts", device=self.device)
        self.c_test, self.delta_test = self.law.sample_pairs(int(n_test), eval_rng, device=self.device)
        probe_rng = self.streams.generator("eval", component=f"{arm_id}_probe", purpose="fixed", device=self.device)
        self.c_probe, self.delta_probe = self.law.sample_pairs(8, probe_rng, device=self.device)
        self.z_probe = torch.randn((8, Z_DIM), generator=probe_rng, device=self.device, dtype=torch.float32)

        self.g_primary_init = (
            self.G.up.weight.detach().clone()
            if isinstance(self.G, _HookLoRABottleneckAdapter)
            else self.G.dec[-1].weight.detach().clone()
        )
        self.d_conv1_init = self.D.conv1.weight.detach().clone()

        self.completed_steps = 0
        self.probes_consumed_total = 0
        self.overshoot_steps = 0
        self.measured_steps = 0
        self.max_delta_rel = 0.0
        self.min_step_scale_overall = 1.0
        self.first_lock_step: int | None = None
        self.min_step_scale_while_err_ge_040 = 1.0
        self.step1_spectral_ratio_g_over_d: float = 0.0
        self.func_disp_ratios: list[float] = []

    def _to_x(self, c: torch.Tensor, delta_t: torch.Tensor) -> torch.Tensor:
        return (c + delta_t) if self.mode == "direct" else delta_t

    def _forward_x(self, c: torch.Tensor, z: torch.Tensor, *, in_training_step: bool) -> torch.Tensor:
        if self.hook_injected:
            assert self.backbone is not None and isinstance(self.G, _HookLoRABottleneckAdapter)
            self.G._current_z = z
            try:
                out = self.precision.call_generator(self.backbone, c, in_training_step=in_training_step)
            finally:
                self.G._current_z = None
            return out if self.mode == "direct" else (out - c)
        z_map = z.reshape(z.shape[0], Z_DIM, 1, 1).expand(z.shape[0], Z_DIM, SPATIAL, SPATIAL)
        cz_map = torch.cat((c, z_map), dim=1)
        pred_d = self.precision.call_generator(self.G, cz_map, in_training_step=in_training_step)
        return self._to_x(c, pred_d)

    def _sample_train_batch(self, rng: torch.Generator, batcher: EpochBatcher | None) -> tuple[torch.Tensor, torch.Tensor]:
        if self.finite_n is not None and batcher is not None:
            idx = batcher.next_indices().to(device=self.device)
            return self.c_train_pool[idx], self.delta_train_pool[idx]
        return self.law.sample_pairs(self.batch_size, rng, device=self.device)

    @torch.no_grad()
    def _probe_delta_and_d(self) -> tuple[torch.Tensor, torch.Tensor]:
        was_g, was_d = self.G.training, self.D.training
        self.G.eval()
        self.D.eval()
        try:
            x_fake = self._forward_x(self.c_probe, self.z_probe, in_training_step=False).detach().float()
            delta_pred = (x_fake - self.c_probe) if self.mode == "direct" else x_fake
            x_real = self._to_x(self.c_probe, self.delta_probe)
            d_out = self.D(x_real, self.c_probe).detach().float()
            return delta_pred, d_out
        finally:
            self.G.train(was_g)
            self.D.train(was_d)

    def step(self) -> dict[str, float]:
        d_rng = self.streams.generator("data", component=f"{self.arm_id}_d", purpose="batches", device=self.device)
        g_rng = self.streams.generator("data", component=f"{self.arm_id}_g", purpose="batches", device=self.device)
        p_d_lat = self.streams.generator("prior", component=f"{self.arm_id}_d", purpose="latent", device=self.device)
        p_d_kn = self.streams.generator("noise", component=f"{self.arm_id}_d", purpose="kernel", device=self.device)
        p_g_lat = self.streams.generator("prior", component=f"{self.arm_id}_g", purpose="latent", device=self.device)
        p_g_kn = self.streams.generator("noise", component=f"{self.arm_id}_g", purpose="kernel", device=self.device)

        is_first = self.completed_steps == 0
        delta_pre, d_pre = self._probe_delta_and_d()

        c_d, d_true_d = self._sample_train_batch(d_rng, self.batcher_d)
        x_real_d = self._to_x(c_d, d_true_d)
        noise = self.policy.begin_step(
            x_real_d, game_record=self.pen_fn.regularizer.record, execution_limit=self.total_steps
        )
        self.precision.set_input_noise_std(noise.input_sigma)
        self.G.eval()
        self.D.train()
        with torch.no_grad():
            z_d, _ = self.prior.sample(self.batch_size, generator=p_d_lat, noise_generator=p_d_kn)
            self.policy.observe_support(z_d)
            x_fake_d = self._forward_x(c_d, z_d, in_training_step=False)
        self.policy.observe_critic_pair(x_real_d, x_fake_d)
        self.opt_d.zero_grad(set_to_none=True)
        d_real = self.precision.call_critic(x_real_d, c_d)
        d_fake = self.precision.call_critic(x_fake_d, c_d)
        dl = self.loss_fn.d_loss(d_real, d_fake)
        with self.streams.fork("noise", component=f"{self.arm_id}_pen", purpose="critic", device=self.device):
            pen = self.pen_fn(self.precision.critic_wrapper, x_real_d, x_fake_d, c_d)
        self.policy.before_critic_backward()
        (dl + pen).backward()
        self.opt_d.step()
        self.policy.after_critic_step()

        c_g, d_true_g = self._sample_train_batch(g_rng, self.batcher_g)
        x_real_g = self._to_x(c_g, d_true_g)
        with critic_g_step_mode(self.D, restore_training=False):
            self.G.train()
            z_g, idx_g = self.prior.sample(self.batch_size, generator=p_g_lat, noise_generator=p_g_kn)
            self.policy.observe_sampled_rows(idx_g)
            x_fake_g = self._forward_x(c_g, z_g, in_training_step=True)
            if hasattr(self.opt_g, "bind_origin_sample"):
                self.opt_g.bind_origin_sample(x_fake_g)
            d_fake_g = self.precision.call_critic(x_fake_g, c_g)
            d_real_g = self.precision.call_critic(x_real_g, c_g).detach()
            gl = self.loss_fn.g_loss(d_fake_g, d_real_g)
            pl = self.recipe.prior_regularization(self.prior.z, regularizer=self.prior_reg, prior=self.prior)
            self.opt_g.zero_grad(set_to_none=True)
            self.policy.before_generator_backward()
            if self.recipe.constraint_geometry_mode != "none":
                constraint_geometry_backward(gl + pl, self.opt_g, (gl,))
            else:
                (gl + pl).backward()
            self.policy.after_generator_backward(loss_gan=gl.detach(), loss_critic=dl.detach())
            self.opt_g.step()
            self.policy.after_generator_step()
        self.policy.finish_step()
        self.completed_steps = int(self.policy.completed_steps)

        if bool(getattr(self.opt_g, "last_probe_consumed", False)):
            self.probes_consumed_total += 1

        if is_first:
            with torch.no_grad():
                g_cur = (
                    self.G.up.weight.detach()
                    if isinstance(self.G, _HookLoRABottleneckAdapter)
                    else self.G.dec[-1].weight.detach()
                )
                dw_g = (g_cur - self.g_primary_init).reshape(g_cur.shape[0], -1).float()
                dw_c1 = (self.D.conv1.weight.detach() - self.d_conv1_init).reshape(128, -1).float()
                g_spec = float(torch.linalg.matrix_norm(dw_g, ord=2).item())
                c1_spec = float(torch.linalg.matrix_norm(dw_c1, ord=2).item())
                self.step1_spectral_ratio_g_over_d = float(g_spec / max(c1_spec, 1e-12))

        delta_post, d_post = self._probe_delta_and_d()
        self.measured_steps += 1
        target_coord_rms = float(self.law.alpha_snr)
        if not torch.isfinite(delta_post).all():
            self.overshoot_steps += 1
            self.max_delta_rel = float("inf")
        else:
            d_rms = float((delta_post - delta_pre).pow(2).mean().sqrt().item())
            y0_rms = float(delta_pre.pow(2).mean().sqrt().item())
            y1_rms = float(delta_post.pow(2).mean().sqrt().item())
            if y0_rms > target_coord_rms and y1_rms < y0_rms:
                cf = min(1.0, (y0_rms - y1_rms) / max(1e-12, d_rms))
                trust_scale = target_coord_rms + cf * (y0_rms - target_coord_rms)
            else:
                trust_scale = target_coord_rms
            delta_rel = d_rms / max(trust_scale, 1e-8)
            self.max_delta_rel = max(self.max_delta_rel, delta_rel)
            # Empirical push residual of edit predictions vs true edit on probe
            emp_push = float(
                (delta_pre.mean(dim=0) - self.delta_probe.float().mean(dim=0)).pow(2).mean().sqrt().item()
                / max(target_coord_rms, 1e-8)
            )
            delta_g_max_ref = 0.045 + 0.16 * min(1.5, emp_push)
            if delta_rel > 1.5 * delta_g_max_ref:
                self.overshoot_steps += 1
            dd_rms = float((d_post - d_pre).pow(2).mean().sqrt().item())
            self.func_disp_ratios.append(float((d_rms / max(target_coord_rms, 1e-8)) / max(dd_rms, 1e-8)))

        cur_ss = float(getattr(self.opt_d.record, "_step_scale", 1.0))
        self.min_step_scale_overall = min(self.min_step_scale_overall, cur_ss)
        if cur_ss <= 0.25 and self.first_lock_step is None:
            self.first_lock_step = self.completed_steps

        return {
            "d_loss": float(dl.detach().item()),
            "g_loss": float(gl.detach().item()),
            "penalty": float(pen.detach().item()),
            "step_scale": cur_ss,
        }

    @torch.no_grad()
    def evaluate(self, *, n_z_per_c: int = 16) -> tuple[dict[str, Any], dict[str, Any]]:
        was_g, was_d = self.G.training, self.D.training
        self.G.eval()
        self.D.eval()
        try:
            eval_z = self.streams.generator("eval", component=f"{self.arm_id}_eval_z", purpose="latent", device=self.device)
            eval_k = self.streams.generator("eval", component=f"{self.arm_id}_eval_k", purpose="kernel", device=self.device)
            n_c = int(self.c_test.shape[0])
            n_z = int(n_z_per_c)
            preds: list[torch.Tensor] = []
            for _ in range(n_z):
                z_ev, _ = self.prior.sample(n_c, generator=eval_z, noise_generator=eval_k)
                x_ev = self._forward_x(self.c_test, z_ev, in_training_step=False)
                d_ev = (x_ev - self.c_test) if self.mode == "direct" else x_ev
                preds.append(d_ev)
            pred_stack = torch.stack(preds, dim=1)  # [N_c, N_z, C, H, W]

            # Evaluate critic logits on train pool vs held-out test vs test fakes for Law 2.4 r_v / acc_gap
            n_rv = min(int(self.c_train_pool.shape[0]), n_c)
            x_tr = self._to_x(self.c_train_pool[:n_rv], self.delta_train_pool[:n_rv])
            x_te = self._to_x(self.c_test[:n_rv], self.delta_test[:n_rv])
            x_fk = self._to_x(self.c_test[:n_rv], pred_stack[:n_rv, 0])
            d_tr = self.D(x_tr, self.c_train_pool[:n_rv]).detach()
            d_te = self.D(x_te, self.c_test[:n_rv]).detach()
            d_fk = self.D(x_fk, self.c_test[:n_rv]).detach()
        finally:
            self.G.train(was_g)
            self.D.train(was_d)

        slope_med = exact_critic_slope_median(
            self.D, x_te, x_fk, c_a=self.c_test[:n_rv], c_b=self.c_test[:n_rv], max_samples=16
        )
        p_flat = pred_stack.detach().cpu().float().reshape(n_c, n_z, -1)
        t_exp = self.delta_test.detach().cpu().float().reshape(n_c, 1, -1).expand_as(p_flat)
        tmp_err = float((p_flat - t_exp).norm().item() / max(float(t_exp.norm().item()), 1e-8))
        cur_ss = float(getattr(self.opt_d.record, "_step_scale", 1.0))
        if math.isfinite(tmp_err) and tmp_err >= 0.40:
            self.min_step_scale_while_err_ge_040 = min(self.min_step_scale_while_err_ge_040, cur_ss)

        overshoot_frac = float(self.overshoot_steps) / float(max(1, self.measured_steps))
        scored = score_combined_slider(
            pred_stack,
            self.delta_test,
            d_tr=d_tr,
            d_te=d_te,
            d_fk=d_fk,
            overshoot_frac=overshoot_frac,
            critic_slope_med=slope_med,
            min_step_scale_while_unconv=self.min_step_scale_while_err_ge_040,
        )
        finite_fr = sorted(r for r in self.func_disp_ratios if math.isfinite(r))
        med_fr = float(finite_fr[len(finite_fr) // 2]) if finite_fr else float("inf")
        telem = collect_mechanism_telemetry(
            self.opt_g,
            self.opt_d,
            t1c_monitor=self.t1c_monitor,
            extra={
                "has_cont_cond": True,
                "mode": self.mode,
                "finite_n": self.finite_n,
                "batch_size": self.batch_size,
                "hook_injected": self.hook_injected,
                "zero_init_up": self.zero_init_up,
                "probes_consumed_total": int(self.probes_consumed_total),
                "overshoot_frac": float(overshoot_frac),
                "max_delta_rel": float(self.max_delta_rel),
                "first_lock_step": self.first_lock_step,
                "min_step_scale_overall": float(self.min_step_scale_overall),
                "min_step_scale_while_err_ge_0.40": float(self.min_step_scale_while_err_ge_040),
                "step1_spectral_ratio_g_over_d": float(self.step1_spectral_ratio_g_over_d),
                "median_func_disp_ratio_g_over_d": med_fr,
                "critic_slope_med": float(slope_med),
            },
        )
        return scored, telem

    def state_dict(self) -> dict[str, Any]:
        return deepcopy(
            {
                "arm_id": self.arm_id,
                "completed_steps": self.completed_steps,
                "probes_consumed_total": self.probes_consumed_total,
                "overshoot_steps": self.overshoot_steps,
                "measured_steps": self.measured_steps,
                "max_delta_rel": self.max_delta_rel,
                "min_step_scale_overall": self.min_step_scale_overall,
                "first_lock_step": self.first_lock_step,
                "min_step_scale_while_err_ge_040": self.min_step_scale_while_err_ge_040,
                "step1_spectral_ratio_g_over_d": self.step1_spectral_ratio_g_over_d,
                "func_disp_ratios": self.func_disp_ratios,
                "batcher_d": (
                    None
                    if self.batcher_d is None
                    else {"perm": self.batcher_d._perm, "pos": self.batcher_d._pos}
                ),
                "batcher_g": (
                    None
                    if self.batcher_g is None
                    else {"perm": self.batcher_g._perm, "pos": self.batcher_g._pos}
                ),
                "G": self.G.state_dict(),
                "D": self.D.state_dict(),
                "prior": self.prior.state_dict(),
                "opt_g": self.opt_g.state_dict(),
                "opt_d": self.opt_d.state_dict(),
                "policy": self.policy.state_dict(),
                "streams": self.streams.state_dict(),
                "loss_t1c": self.loss_fn.t1c.state_dict() if hasattr(self.loss_fn, "t1c") else None,
                "loss_t1c_ell_py": (
                    bool(getattr(self.loss_fn.t1c, "_ell_init_py", False))
                    if hasattr(self.loss_fn, "t1c")
                    else False
                ),
                **self.recipe.prior_regularizer_checkpoint(self.prior_reg),
            }
        )

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.completed_steps = int(state["completed_steps"])
        self.probes_consumed_total = int(state["probes_consumed_total"])
        self.overshoot_steps = int(state["overshoot_steps"])
        self.measured_steps = int(state["measured_steps"])
        self.max_delta_rel = float(state["max_delta_rel"])
        self.min_step_scale_overall = float(state["min_step_scale_overall"])
        self.first_lock_step = state["first_lock_step"]
        self.min_step_scale_while_err_ge_040 = float(state["min_step_scale_while_err_ge_040"])
        self.step1_spectral_ratio_g_over_d = float(state["step1_spectral_ratio_g_over_d"])
        self.func_disp_ratios = list(state["func_disp_ratios"])
        if self.batcher_d is not None and state.get("batcher_d") is not None:
            self.batcher_d._perm = state["batcher_d"]["perm"]
            self.batcher_d._pos = int(state["batcher_d"]["pos"])
        if self.batcher_g is not None and state.get("batcher_g") is not None:
            self.batcher_g._perm = state["batcher_g"]["perm"]
            self.batcher_g._pos = int(state["batcher_g"]["pos"])
        self.G.load_state_dict(state["G"])
        self.D.load_state_dict(state["D"])
        self.prior.load_state_dict(state["prior"])
        self.opt_g.load_state_dict(state["opt_g"])
        self.opt_d.load_state_dict(state["opt_d"])
        self.policy.load_state_dict(state["policy"])
        self.streams.load_state_dict(state["streams"])
        if hasattr(self.loss_fn, "t1c") and state.get("loss_t1c") is not None:
            self.loss_fn.t1c.load_state_dict(state["loss_t1c"])
            self.loss_fn.t1c._ell_init_py = bool(state.get("loss_t1c_ell_py", False))
        self.recipe.restore_prior_regularizer(self.prior_reg, state.get("prior_regularizer"))

    def comparable_tensors(self) -> dict[str, torch.Tensor]:
        g_t = self.G.up.weight if isinstance(self.G, _HookLoRABottleneckAdapter) else self.G.dec[-1].weight
        return {
            "g_primary": g_t,
            "d_conv1": self.D.conv1.weight,
            "prior_z": self.prior.z,
            "step_scale": torch.tensor([float(getattr(self.opt_d.record, "_step_scale", 1.0))]),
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
    """Run Exp 7 combined slider-network-shape integration stress test."""
    _ = out_dir
    t0 = time.perf_counter()
    dev = resolve_device(device)
    selected = list(ARM_SPECS.keys()) if not arms else [a for a in arms if a in ARM_SPECS]
    if not selected:
        raise ValueError(f"no valid Exp 7 arms in {arms!r}; valid={list(ARM_SPECS)}")

    total_steps = 12 if smoke else 1200
    num_obs = 4 if smoke else 24
    min_stable = 2 if smoke else 5
    n_test = 16 if smoke else N_TEST
    n_z_eval = 4 if smoke else 16
    sched = set(eval_schedule(total_steps, num_obs))

    with deterministic_scope(seed=seed, device=dev):
        scorer_ctrl = exp7_scorer_controls(seed=seed)
        if not scorer_ctrl["all_matched"]:
            raise RuntimeError(f"Exp 7 scorer controls failed: {scorer_ctrl}")

        arm_results: dict[str, Any] = {}
        cohort_info: dict[str, Any] | None = None

        for arm_id in selected:
            ts = time.perf_counter()
            fix = Exp7ArmFixture(
                arm_id,
                device=dev,
                seed=seed,
                total_steps=total_steps,
                recipe_name=recipe_name,
                n_test=n_test,
            )
            if cohort_info is None:
                cohort_info = runtime_cohort(dev, fix.recipe)
            observations: list[dict[str, Any]] = []
            last_telem: dict[str, Any] = {}
            for step_idx in range(1, total_steps + 1):
                fix.step()
                if step_idx in sched:
                    scored, telem = fix.evaluate(n_z_per_c=n_z_eval)
                    last_telem = telem
                    observations.append(
                        {
                            "step": step_idx,
                            "metrics": scored["metrics"],
                            "telemetry": telem,
                        }
                    )
                    log_line(
                        f"[exp7] arm={arm_id} step={step_idx}/{total_steps} "
                        f"err={scored['metrics']['rel_delta_l2_err']:.3f} "
                        f"cos={scored['metrics']['delta_cos']:.3f} "
                        f"rv={scored['metrics']['r_v']:.2f} "
                        f"zsp={scored['metrics']['spurious_z_spread_ratio']:.3f} "
                        f"ov={scored['metrics']['overshoot_frac']:.3f} "
                        f"ss={telem['step_scale']:.2f} pm={telem['p_mem']:.2f}"
                    )
            fix.t1c_monitor.close()
            grade = grade_sustained_observations(
                observations, THRESHOLDS, min_stable_checks=min_stable, total_steps=total_steps
            )
            arm_results[arm_id] = {
                "role": fix.spec["role"],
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
                "precision": fix.precision.receipt(),
                "elapsed_seconds": round(time.perf_counter() - ts, 3),
            }

    prim_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] == "primary"}
    ctrl_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] in ("positive_control", "control")}
    if smoke:
        v_status = "SMOKE_OK"
        v_summary = f"smoke complete ({len(arm_results)} arms)"
    else:
        controls_ok = all(o == OUTCOME_PASS for o in ctrl_out.values()) if ctrl_out else True
        if not controls_ok:
            v_status = "INCONCLUSIVE_CONTROL_FAIL"
            v_summary = f"Control arm failed: {ctrl_out}"
        elif any(o == OUTCOME_FAIL for o in prim_out.values()):
            v_status = "CONFIRMED_FAIL"
            v_summary = f"Combined slider shape FAILED: primary={prim_out}; controls={ctrl_out}"
        elif prim_out and all(o == OUTCOME_PASS for o in prim_out.values()):
            v_status = "FALSIFIED"
            v_summary = f"Combined slider shape PASSED under stock unified_v20: primary={prim_out}"
        else:
            v_status = "SMOKE_OK"
            v_summary = f"subset complete: {prim_out}"

    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "title": TITLE,
        "laws": LAWS,
        "seed": int(seed),
        "smoke": bool(smoke),
        "recipe_name": str(recipe_name),
        "cohort": cohort_info or runtime_cohort(dev),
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
