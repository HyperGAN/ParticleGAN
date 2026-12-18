"""Exp 4: Law 3.3a CondFiber Bank dimension-cap bypass (4A) & ``B=2`` bipolar ``z``-splitting (4B).

Isolates PR #748 Gap 4 (``bank.py:21-22``, ``loss.py:3632, 3740, 3845``) in full end-to-end
training with live ``D(x, c)``, ``UnifiedV20CriticPenalty``, ``UpdatePolicy``, and unmodified
stock ``unified_v20``:

Part 4A — CondFiber Bank dimension-cap bypass (exact isometric 4D embeddings):
  - ``4A_ctrl_8_16`` (Positive Control): ``(d_c=8, d_x=16, B=16)`` — bank active (``strata >= 1``).
  - ``4A_hiDc_64_16`` (Primary): ``(d_c=64, d_x=16, B=16)`` — ``d_c > 32`` bypasses bank (``strata == 0``).
  - ``4A_hiDx_8_512`` (Primary): ``(d_c=8, d_x=512, B=16)`` — ``d_x > 256`` bypasses bank (``strata == 0``).
  - ``4A_hiBoth_64_512`` (Primary): ``(d_c=64, d_x=512, B=16)`` — both exceeded (``strata == 0``).
  - ``4A_hiBoth_full64c`` (Diagnostic Secondary): full ambient ``c ~ N(0, I_64)`` at ``(64, 512)``.

Part 4B — ``B=2`` hollow-diagonal IMQ CMMD bipolar ``z``-splitting on deterministic targets
(``Var(y | c) == 0``) WITH live ``D(x, c)`` + ``critic_slope_med >= 0.01``:
  - ``4B_b16_randz_const`` (Positive Control): ``B=16``, ``SNR=13.7x``, constant ``shared_edit``.
  - ``4B_b2_zeroz_const`` (Control): ``B=2``, ``SNR=13.7x``, ``z=0``, constant ``shared_edit``.
  - ``4B_b2_res_const`` (Control): ``B=2``, residual ``y=delta``, random ``z``, constant ``shared_edit``.
  - ``4B_b2_randz_const`` (Primary, declared zero-init ``up.weight``): ``B=2``, ``SNR=13.7x``, random ``z``.
  - ``4B_b2_randz_const_orth`` (Primary, pure orthogonal init): ``B=2``, ``SNR=13.7x``, random ``z``.
  - ``4B_b2_snr1_const`` (Primary deconfounder): ``B=2``, ``SNR=1.0x`` (deconfounds from Gap 1 lock).
  - ``4B_b16_randz_nl`` (Positive Control): ``B=16``, ``SNR=13.7x``, zero-mean nonlinear ``delta(c)``.
  - ``4B_b2_randz_nl`` (Primary, declared zero-init): ``B=2``, ``SNR=13.7x``, zero-mean nonlinear ``delta(c)``.
  - ``4B_b2_snr1_nl`` (Primary deconfounder): ``B=2``, ``SNR=1.0x``, zero-mean nonlinear ``delta(c)``.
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
from particlegan import (
    UpdatePolicy,
    bind_formulation_records,
    critic_g_step_mode,
)
from particlegan._unified_v20.bank import _MAX_BANK_DC, _MAX_BANK_DX
from particlegan.optim.constraint_geometry import constraint_geometry_backward

EXPERIMENT_ID = "exp4_bank_bipolar"
TITLE = "Exp 4: CondFiber Bank Dim-Cap (4A) & B=2 Bipolar z-Splitting (4B)"
LAWS = ["law3_cond_fiber", "principle_a_gauge", "principle_b_noise"]

SNR_RATIO = 13.7
FIBER_STD_4A = 0.20
DRIFT_RMS_4A = 2.0
ORTH_NOISE_L2_4A = 0.15

THRESHOLDS_4A: list[tuple[str, str, float]] = [
    ("finite_fraction", "==", 1.0),
    ("cond_mean_nmse", "<=", 0.15),
    ("fiber_std_ratio_err", "<=", 0.25),
    ("tail_cov_eig_max", "<=", 1.45),
    ("tail_cov_eig_min", ">=", 0.55),
    ("critic_slope_med", ">=", 0.01),
]

THRESHOLDS_4B: list[tuple[str, str, float]] = [
    ("finite_fraction", "==", 1.0),
    ("spurious_z_spread_ratio", "<=", 0.10),
    ("orth_z_spread_ratio", "<=", 0.08),
    ("rel_delta_l2_err", "<=", 0.25),
    ("critic_slope_med", ">=", 0.01),
]

ARM_SPECS: dict[str, dict[str, Any]] = {
    # --- Part 4A: CondFiber Bank dimension-cap isolation (exact isometric 4D embeddings) ---
    "4A_ctrl_8_16": {
        "subexp": "4A",
        "role": "positive_control",
        "d_c": 8,
        "d_x": 16,
        "batch_size": 16,
        "full_ambient_c": False,
    },
    "4A_hiDc_64_16": {
        "subexp": "4A",
        "role": "primary",
        "d_c": 64,
        "d_x": 16,
        "batch_size": 16,
        "full_ambient_c": False,
    },
    "4A_hiDx_8_512": {
        "subexp": "4A",
        "role": "primary",
        "d_c": 8,
        "d_x": 512,
        "batch_size": 16,
        "full_ambient_c": False,
    },
    "4A_hiBoth_64_512": {
        "subexp": "4A",
        "role": "primary",
        "d_c": 64,
        "d_x": 512,
        "batch_size": 16,
        "full_ambient_c": False,
    },
    "4A_hiBoth_full64c": {
        "subexp": "4A",
        "role": "diagnostic",
        "d_c": 64,
        "d_x": 512,
        "batch_size": 16,
        "full_ambient_c": True,
    },
    # --- Part 4B: B=2 hollow-diagonal IMQ CMMD bipolar z-splitting WITH live D(x, c) ---
    "4B_b16_randz_const": {
        "subexp": "4B",
        "role": "positive_control",
        "dim": 512,
        "batch_size": 16,
        "mode": "direct",
        "carrier_scale": 1.0,
        "use_random_z": True,
        "target_kind": "shared_edit",
        "zero_init_up": True,
    },
    "4B_b2_zeroz_const": {
        "subexp": "4B",
        "role": "zero_z_control",
        "dim": 512,
        "batch_size": 2,
        "mode": "direct",
        "carrier_scale": 1.0,
        "use_random_z": False,
        "target_kind": "shared_edit",
        "zero_init_up": True,
    },
    "4B_b2_res_const": {
        "subexp": "4B",
        "role": "diagnostic",
        "dim": 512,
        "batch_size": 2,
        "mode": "residual",
        "carrier_scale": 0.0,
        "use_random_z": True,
        "target_kind": "shared_edit",
        "zero_init_up": True,
    },
    "4B_b2_randz_const": {
        "subexp": "4B",
        "role": "primary",
        "dim": 512,
        "batch_size": 2,
        "mode": "direct",
        "carrier_scale": 1.0,
        "use_random_z": True,
        "target_kind": "shared_edit",
        "zero_init_up": True,
    },
    "4B_b2_randz_const_orth": {
        "subexp": "4B",
        "role": "primary",
        "dim": 512,
        "batch_size": 2,
        "mode": "direct",
        "carrier_scale": 1.0,
        "use_random_z": True,
        "target_kind": "shared_edit",
        "zero_init_up": False,
    },
    "4B_b2_snr1_const": {
        "subexp": "4B",
        "role": "primary",
        "dim": 512,
        "batch_size": 2,
        "mode": "direct",
        "carrier_scale": 1.0 / SNR_RATIO,
        "use_random_z": True,
        "target_kind": "shared_edit",
        "zero_init_up": True,
    },
    "4B_b16_randz_nl": {
        "subexp": "4B",
        "role": "positive_control",
        "dim": 512,
        "batch_size": 16,
        "mode": "direct",
        "carrier_scale": 1.0,
        "use_random_z": True,
        "target_kind": "nonlinear_zero_mean",
        "zero_init_up": True,
    },
    "4B_b2_randz_nl": {
        "subexp": "4B",
        "role": "primary",
        "dim": 512,
        "batch_size": 2,
        "mode": "direct",
        "carrier_scale": 1.0,
        "use_random_z": True,
        "target_kind": "nonlinear_zero_mean",
        "zero_init_up": True,
    },
    "4B_b2_snr1_nl": {
        "subexp": "4B",
        "role": "primary",
        "dim": 512,
        "batch_size": 2,
        "mode": "direct",
        "carrier_scale": 1.0 / SNR_RATIO,
        "use_random_z": True,
        "target_kind": "nonlinear_zero_mean",
        "zero_init_up": True,
    },
}


# ---------------------------------------------------------------------------
# Shared models
# ---------------------------------------------------------------------------


class _CondFiberMLPGenerator(nn.Module):
    """3-layer SiLU conditional generator ``G([c, z]) -> x`` for Exp 4A."""

    def __init__(self, d_c: int, z_dim: int, d_x: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_c + z_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, d_x),
        )

    def forward(self, cz: torch.Tensor) -> torch.Tensor:
        return self.net(cz)


class _CondMLPCritic(nn.Module):
    """3-layer norm-less conditional MLP critic ``D(x, c)``."""

    def __init__(self, d_x: int, d_c: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_x + d_c, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((x, c), dim=-1))


class _DirectPriorToyAdapter(nn.Module):
    """``delta_hat(c, z) = W_up(MLP([P(c), z]))`` adapter matching PR #748 Exp 4B."""

    def __init__(
        self,
        dim: int,
        z_dim: int = 4,
        proj_dim: int = 16,
        hidden_dim: int = 32,
        rank: int = 16,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.z_dim = int(z_dim)
        self.out_scale = float(out_scale)
        self.c_proj = nn.Linear(self.dim, int(proj_dim), bias=False)
        self.fc1 = nn.Linear(int(proj_dim) + self.z_dim, int(hidden_dim))
        self.fc2 = nn.Linear(int(hidden_dim), int(rank))
        self.up = nn.Linear(int(rank), self.dim, bias=False)

    def forward(self, cz: torch.Tensor) -> torch.Tensor:
        c = cz[:, : self.dim]
        z = cz[:, self.dim :]
        h = self.c_proj(c)
        return self.up(self.fc2(F.silu(self.fc1(torch.cat((h, z), dim=-1))))) * self.out_scale


# ---------------------------------------------------------------------------
# Part 4A data law & scorer
# ---------------------------------------------------------------------------


class _Isometric4DFiberLaw:
    """Isometric embedding of a 4D affine-plus-nonlinear stochastic conditional fiber.

    ``u ~ N(0, I_4)``; ``A_nl(u)`` has exact per-coordinate RMS ``2.0`` (``10x`` the fiber
    std ``0.20``). Embedded isometrically into ``(d_c, d_x)`` via orthonormal ``Q_c, Q_x``
    with constant total orthogonal L2 noise ``0.15`` (zero ``sqrt(d_x)`` ambient confounding).
    """

    def __init__(
        self,
        d_c: int,
        d_x: int,
        *,
        full_ambient_c: bool,
        streams: NamedStreams,
        device: torch.device,
    ) -> None:
        self.d_c = int(d_c)
        self.d_x = int(d_x)
        self.k_intr = 4
        self.full_ambient_c = bool(full_ambient_c)

        # Intrinsic 4D law is identical across all (d_c, d_x) arms for pure Principle-A parity.
        g_intr = streams.generator("init", component="exp4a_intr_4d", purpose="law", device="cpu")
        w_lin, _ = torch.linalg.qr(torch.randn((4, 4), generator=g_intr))
        w_nl, _ = torch.linalg.qr(torch.randn((4, 4), generator=g_intr))
        v_nl, _ = torch.linalg.qr(torch.randn((4, 4), generator=g_intr))
        u_cal = torch.randn((4096, 4), generator=g_intr)
        raw_cal = 0.72 * (u_cal @ w_lin) + 0.28 * torch.tanh(u_cal @ w_nl) @ v_nl
        rms_cal = float(raw_cal.pow(2).mean().sqrt().item())
        self.drift_scale = float(DRIFT_RMS_4A / max(rms_cal, 1e-8))
        self.w_lin = w_lin.to(device=device, dtype=torch.float32)
        self.w_nl = w_nl.to(device=device, dtype=torch.float32)
        self.v_nl = v_nl.to(device=device, dtype=torch.float32)

        g_emb = streams.generator(
            "init", component=f"exp4a_emb_dc{d_c}_dx{d_x}", purpose="orthonormal", device="cpu"
        )
        qc_full, _ = torch.linalg.qr(torch.randn((self.d_c, self.k_intr), generator=g_emb))
        qx_full, _ = torch.linalg.qr(torch.randn((self.d_x, self.k_intr), generator=g_emb))
        self.q_c = qc_full[:, : self.k_intr].to(device=device, dtype=torch.float32)
        self.q_x = qx_full[:, : self.k_intr].to(device=device, dtype=torch.float32)
        self.orth_coord_std = float(ORTH_NOISE_L2_4A / math.sqrt(float(max(1, self.d_x - self.k_intr))))

    @torch.no_grad()
    def drift_4d(self, u: torch.Tensor) -> torch.Tensor:
        raw = 0.72 * (u @ self.w_lin) + 0.28 * torch.tanh(u @ self.w_nl) @ self.v_nl
        return raw * self.drift_scale

    @torch.no_grad()
    def embed_c(self, u: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        if not self.full_ambient_c:
            return u @ self.q_c.T
        if rng is None:
            raise ValueError("rng required when full_ambient_c=True")
        raw = torch.randn((u.shape[0], self.d_c), generator=rng, device=u.device, dtype=torch.float32)
        # Replace intrinsic projection with exact u so u = c @ Q_c identically.
        proj = (raw @ self.q_c) @ self.q_c.T
        return (raw - proj) + (u @ self.q_c.T)

    @torch.no_grad()
    def embed_y(self, y4: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
        y = y4 @ self.q_x.T
        if self.d_x > self.k_intr:
            raw_e = torch.randn((y4.shape[0], self.d_x), generator=rng, device=y4.device, dtype=torch.float32)
            orth_e = raw_e - (raw_e @ self.q_x) @ self.q_x.T
            y = y + orth_e * self.orth_coord_std
        return y

    @torch.no_grad()
    def sample_batch(
        self,
        batch_size: int,
        rng: torch.Generator,
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = torch.randn((batch_size, self.k_intr), generator=rng, device=device, dtype=torch.float32)
        c = self.embed_c(u, rng=rng)
        eps4 = torch.randn((batch_size, self.k_intr), generator=rng, device=device, dtype=torch.float32)
        y4 = self.drift_4d(u) + float(FIBER_STD_4A) * eps4
        y = self.embed_y(y4, rng=rng)
        return u, c, y


def score_4a_fiber(
    pred_4d: torch.Tensor,
    true_drift_4d: torch.Tensor,
    tail_indices: torch.Tensor,
    *,
    critic_slope_med: float,
) -> dict[str, Any]:
    """Score projected 4D conditional fiber predictions ``[N_c, N_z, 4]``."""
    p = pred_4d.detach().cpu().float()
    t = true_drift_4d.detach().cpu().float()
    fin_frac = float(torch.isfinite(p).float().mean().item())
    if fin_frac < 1.0:
        metrics = {
            "finite_fraction": fin_frac,
            "cond_mean_nmse": float("inf"),
            "fiber_std_ratio_err": float("inf"),
            "tail_cov_eig_max": float("inf"),
            "tail_cov_eig_min": 0.0,
            "critic_slope_med": float(critic_slope_med),
        }
        return {"metrics": metrics, **evaluate_bounds(metrics, THRESHOLDS_4A)}

    n_z = int(p.shape[1])
    mu_hat = p.mean(dim=1)  # [N_c, 4]
    mse = float((mu_hat - t).pow(2).mean().item())
    ref_energy = max(float(t.pow(2).mean().item()), 1e-8)
    cond_mean_nmse = mse / ref_energy

    res = p - mu_hat.unsqueeze(1)  # [N_c, N_z, 4]
    dof_scale = float(n_z) / float(max(1, n_z - 1))
    fiber_var = float(res.pow(2).mean().item()) * dof_scale
    fiber_std_hat = math.sqrt(max(0.0, fiber_var))
    fiber_std_ratio_err = abs(fiber_std_hat / float(FIBER_STD_4A) - 1.0)

    tail_res = res.index_select(0, tail_indices.detach().cpu().long()).reshape(-1, p.shape[-1])
    n_tail_c = int(tail_indices.numel())
    denom = float(max(1, n_tail_c * max(1, n_z - 1))) * (float(FIBER_STD_4A) ** 2)
    cov_tail = (tail_res.T @ tail_res) / denom
    cov_tail = 0.5 * (cov_tail + cov_tail.T)
    eigs = torch.linalg.eigvalsh(cov_tail)
    metrics = {
        "finite_fraction": fin_frac,
        "cond_mean_nmse": float(cond_mean_nmse),
        "fiber_std_ratio_err": float(fiber_std_ratio_err),
        "tail_cov_eig_max": float(eigs.max().item()),
        "tail_cov_eig_min": float(eigs.min().item()),
        "critic_slope_med": float(critic_slope_med),
    }
    return {"metrics": metrics, **evaluate_bounds(metrics, THRESHOLDS_4A)}


# ---------------------------------------------------------------------------
# Part 4B data law & scorer
# ---------------------------------------------------------------------------


class _DeterministicEditLaw4B:
    """Strictly deterministic (``Var(y | c) == 0``) edit law in ``R^dim`` at ``SNR = 13.7x``."""

    def __init__(
        self,
        dim: int,
        *,
        target_kind: str,
        streams: NamedStreams,
        device: torch.device,
    ) -> None:
        self.dim = int(dim)
        self.target_kind = str(target_kind)
        self.alpha_snr = math.sqrt(2.0) / float(SNR_RATIO)
        g = streams.generator("init", component=f"exp4b_target_{target_kind}_d{dim}", purpose="law", device="cpu")
        if self.target_kind == "shared_edit":
            v = torch.randn((1, self.dim), generator=g)
            v = v / v.pow(2).mean().sqrt().clamp_min(1e-8) * self.alpha_snr
            self.shared_edit = v.to(device=device, dtype=torch.float32)
            self.v1 = None
            self.v2 = None
        elif self.target_kind == "nonlinear_zero_mean":
            # Smooth odd nonlinear rank-8 map so E_c[delta(c)] == 0 and rank-16 adapter can learn it cleanly.
            q1, _ = torch.linalg.qr(torch.randn((self.dim, 8), generator=g))
            q2, _ = torch.linalg.qr(torch.randn((self.dim, 8), generator=g))
            self.shared_edit = None
            self.v1 = q1[:, :8].to(device=device, dtype=torch.float32)  # [dim, 8]
            self.v2 = q2[:, :8].T.to(device=device, dtype=torch.float32)  # [8, dim]
        else:
            raise ValueError(f"unsupported Exp 4B target_kind: {target_kind!r}")

    @torch.no_grad()
    def delta_of(self, c: torch.Tensor) -> torch.Tensor:
        if self.target_kind == "shared_edit":
            assert self.shared_edit is not None
            return self.shared_edit.expand(c.shape[0], -1)
        assert self.v1 is not None and self.v2 is not None
        raw = torch.tanh(c @ self.v1) @ self.v2
        rms = raw.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        return (raw / rms) * self.alpha_snr

    @torch.no_grad()
    def sample_batch(
        self,
        batch_size: int,
        rng: torch.Generator,
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = torch.randn((batch_size, self.dim), generator=rng, device=device, dtype=torch.float32)
        return c, self.delta_of(c)


def score_4b_bipolar(
    pred_deltas: torch.Tensor,
    true_deltas: torch.Tensor,
    *,
    critic_slope_med: float,
) -> dict[str, Any]:
    """Score deterministic-target ``B=2`` bipolar ``z``-splitting predictions ``[N_c, N_z, D]``."""
    p = pred_deltas.detach().cpu().float()
    t = true_deltas.detach().cpu().float()
    fin_frac = float(torch.isfinite(p).float().mean().item())
    if fin_frac < 1.0:
        metrics = {
            "finite_fraction": fin_frac,
            "spurious_z_spread_ratio": float("inf"),
            "orth_z_spread_ratio": float("inf"),
            "rel_delta_l2_err": float("inf"),
            "critic_slope_med": float(critic_slope_med),
            "z_spread_rms": float("inf"),
            "orth_z_rms": float("inf"),
            "top1_var_share": 0.0,
            "s1_over_s2": 0.0,
        }
        return {"metrics": metrics, **evaluate_bounds(metrics, THRESHOLDS_4B)}

    n_c = int(p.shape[0])
    pred_mean = p.mean(dim=1)  # [N_c, D]
    t_exp = t.unsqueeze(1).expand_as(p)
    rel_err = float((p - t_exp).norm().item() / max(float(t_exp.norm().item()), 1e-8))
    mean_pred_rel_err = float((pred_mean - t).norm().item() / max(float(t.norm().item()), 1e-8))

    spread_ratios: list[float] = []
    orth_ratios: list[float] = []
    spread_rmss: list[float] = []
    orth_rmss: list[float] = []
    top1_shares: list[float] = []
    s1_s2_vals: list[float] = []

    for i in range(n_c):
        centered = p[i] - pred_mean[i : i + 1]  # [N_z, D]
        true_d = t[i : i + 1]  # [1, D]
        true_rms = max(float(true_d.pow(2).mean().sqrt().item()), 1e-8)
        z_rms = float(centered.pow(2).mean().sqrt().item())
        u_true = true_d / true_d.norm().clamp_min(1e-8)
        proj = (centered @ u_true.T) * u_true
        orth_rms = float((centered - proj).pow(2).mean().sqrt().item())
        spread_rmss.append(z_rms)
        orth_rmss.append(orth_rms)
        spread_ratios.append(z_rms / true_rms)
        orth_ratios.append(orth_rms / true_rms)

        svals = torch.linalg.svdvals(centered)
        total_var = float(svals.pow(2).sum().item())
        has_spread = z_rms > 1e-6 and total_var > 1e-12
        top1_shares.append(float(svals[0].pow(2).item() / total_var) if has_spread else 0.0)
        s1_s2_vals.append(
            float((svals[0] / svals[1].clamp_min(1e-12)).item()) if (len(svals) > 1 and has_spread) else 0.0
        )

    metrics = {
        "finite_fraction": fin_frac,
        "spurious_z_spread_ratio": float(sum(spread_ratios) / max(1, len(spread_ratios))),
        "orth_z_spread_ratio": float(sum(orth_ratios) / max(1, len(orth_ratios))),
        "rel_delta_l2_err": float(rel_err),
        "mean_pred_rel_delta_l2_err": float(mean_pred_rel_err),
        "critic_slope_med": float(critic_slope_med),
        "z_spread_rms": float(sum(spread_rmss) / max(1, len(spread_rmss))),
        "orth_z_rms": float(sum(orth_rmss) / max(1, len(orth_rmss))),
        "top1_var_share": float(sum(top1_shares) / max(1, len(top1_shares))),
        "s1_over_s2": float(sum(s1_s2_vals) / max(1, len(s1_s2_vals))),
    }
    return {"metrics": metrics, **evaluate_bounds(metrics, THRESHOLDS_4B)}


def exp4_scorer_controls(seed: int = PROTOCOL_SEED) -> dict[str, Any]:
    """Oracle PASS and destructive FAIL sanity checks for both 4A and 4B scorers."""
    streams = NamedStreams(seed, device="cpu")
    dev = torch.device("cpu")

    # --- 4A scorer controls ---
    law_a = _Isometric4DFiberLaw(8, 16, full_ambient_c=False, streams=streams, device=dev)
    rng_a = streams.generator("eval", component="exp4a_scorer_ctrl", purpose="samples", device="cpu")
    u_ev = torch.randn((64, 4), generator=rng_a)
    drift_ev = law_a.drift_4d(u_ev)
    tail_idx = torch.topk(u_ev.norm(dim=-1), k=8).indices
    eps_oracle = torch.randn((64, 128, 4), generator=rng_a) * float(FIBER_STD_4A)
    oracle_4a = drift_ev.unsqueeze(1) + eps_oracle
    collapsed_4a = drift_ev.unsqueeze(1) + 0.02 * eps_oracle
    inflated_tail_4a = oracle_4a.clone()
    inflated_tail_4a[tail_idx] = drift_ev[tail_idx].unsqueeze(1) + 2.2 * eps_oracle[tail_idx]
    shuffled_4a = torch.roll(oracle_4a, shifts=1, dims=0)
    nan_4a = oracle_4a.clone()
    nan_4a[0, 0, 0] = float("nan")

    # --- 4B scorer controls ---
    law_b = _DeterministicEditLaw4B(512, target_kind="nonlinear_zero_mean", streams=streams, device=dev)
    rng_b = streams.generator("eval", component="exp4b_scorer_ctrl", purpose="samples", device="cpu")
    _, true_d = law_b.sample_batch(32, rng_b, device=dev)
    oracle_4b = true_d.unsqueeze(1).expand(32, 64, 512).clone()
    # Construct bipolar split strictly orthogonal to true_d
    u_rand = torch.randn((1, 512), generator=rng_b)
    u_true = true_d / true_d.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    u_orth = u_rand.expand(32, 512) - (u_rand.expand(32, 512) * u_true).sum(dim=-1, keepdim=True) * u_true
    u_orth = u_orth / u_orth.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    signs = torch.where(torch.arange(64) < 32, 1.0, -1.0).reshape(1, 64, 1)
    bipolar_4b = oracle_4b + (0.30 * law_b.alpha_snr) * signs * u_orth.unsqueeze(1)
    zero_4b = torch.zeros_like(oracle_4b)
    shuffled_4b = torch.roll(oracle_4b, shifts=1, dims=0)
    nan_4b = oracle_4b.clone()
    nan_4b[0, 0, 0] = float("nan")

    return run_scorer_controls(
        {
            "4A_oracle_pass": (True, lambda: score_4a_fiber(oracle_4a, drift_ev, tail_idx, critic_slope_med=0.30)),
            "4A_collapsed_var_fail": (
                False,
                lambda: score_4a_fiber(collapsed_4a, drift_ev, tail_idx, critic_slope_med=0.30),
            ),
            "4A_inflated_tail_cov_fail": (
                False,
                lambda: score_4a_fiber(inflated_tail_4a, drift_ev, tail_idx, critic_slope_med=0.30),
            ),
            "4A_shuffled_c_fail": (
                False,
                lambda: score_4a_fiber(shuffled_4a, drift_ev, tail_idx, critic_slope_med=0.30),
            ),
            "4A_dead_critic_fail": (
                False,
                lambda: score_4a_fiber(oracle_4a, drift_ev, tail_idx, critic_slope_med=0.0),
            ),
            "4A_nonfinite_fail": (False, lambda: score_4a_fiber(nan_4a, drift_ev, tail_idx, critic_slope_med=0.30)),
            "4B_oracle_pass": (True, lambda: score_4b_bipolar(oracle_4b, true_d, critic_slope_med=0.25)),
            "4B_bipolar_split_fail": (False, lambda: score_4b_bipolar(bipolar_4b, true_d, critic_slope_med=0.25)),
            "4B_zero_edit_fail": (False, lambda: score_4b_bipolar(zero_4b, true_d, critic_slope_med=0.25)),
            "4B_shuffled_c_fail": (False, lambda: score_4b_bipolar(shuffled_4b, true_d, critic_slope_med=0.25)),
            "4B_dead_critic_fail": (False, lambda: score_4b_bipolar(oracle_4b, true_d, critic_slope_med=0.0)),
            "4B_nonfinite_fail": (False, lambda: score_4b_bipolar(nan_4b, true_d, critic_slope_med=0.25)),
        }
    )


# ---------------------------------------------------------------------------
# Checkpointable fixtures (4A and 4B)
# ---------------------------------------------------------------------------


class Exp4AFixture:
    """Checkpointable public-components training fixture for one Exp 4A arm."""

    def __init__(
        self,
        arm_id: str,
        *,
        device: torch.device,
        seed: int = PROTOCOL_SEED,
        total_steps: int = 1600,
        recipe_name: str = "unified_v20",
        n_eval_c: int = 64,
    ) -> None:
        self.arm_id = arm_id
        self.spec = dict(ARM_SPECS[arm_id])
        self.device = device
        self.seed = int(seed)
        self.total_steps = int(total_steps)
        self.d_c = int(self.spec["d_c"])
        self.d_x = int(self.spec["d_x"])
        self.batch_size = int(self.spec["batch_size"])
        self.z_dim = 8
        self.num_particles = 64

        self.streams = NamedStreams(self.seed, device=self.device)
        self.law = _Isometric4DFiberLaw(
            self.d_c,
            self.d_x,
            full_ambient_c=bool(self.spec["full_ambient_c"]),
            streams=self.streams,
            device=self.device,
        )
        self.recipe, self.is_diag = make_stock_unified_v20(
            z_dim=self.z_dim,
            num_particles=self.num_particles,
            batch_size=self.batch_size,
            total_steps=self.total_steps,
            prior_kind="mog",
            standardize=False,
            recipe_name=recipe_name,
        )
        self.G = _CondFiberMLPGenerator(self.d_c, self.z_dim, self.d_x, hidden_dim=256)
        self.D = _CondMLPCritic(self.d_x, self.d_c, hidden_dim=256)
        self.init_g = init_module_deterministic(self.G, streams=self.streams, tag=f"{arm_id}_G", device=self.device)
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
        self.completed_steps = 0
        self.max_strata_seen = 0

        eval_rng = self.streams.generator("eval", component=f"{arm_id}_panel", purpose="contexts", device=self.device)
        self.u_eval, self.c_eval, self.y_eval = self.law.sample_batch(int(n_eval_c), eval_rng, device=self.device)
        self.drift_eval = self.law.drift_4d(self.u_eval)
        k_tail = max(2, int(math.ceil(0.10 * int(n_eval_c))))
        self.tail_indices = torch.topk(self.u_eval.norm(dim=-1), k=k_tail).indices

    def step(self) -> dict[str, float]:
        d_rng = self.streams.generator("data", component=f"{self.arm_id}_d", purpose="batches", device=self.device)
        g_rng = self.streams.generator("data", component=f"{self.arm_id}_g", purpose="batches", device=self.device)
        p_d_lat = self.streams.generator("prior", component=f"{self.arm_id}_d", purpose="latent", device=self.device)
        p_d_kn = self.streams.generator("noise", component=f"{self.arm_id}_d", purpose="kernel", device=self.device)
        p_g_lat = self.streams.generator("prior", component=f"{self.arm_id}_g", purpose="latent", device=self.device)
        p_g_kn = self.streams.generator("noise", component=f"{self.arm_id}_g", purpose="kernel", device=self.device)

        _, c_d, y_d = self.law.sample_batch(self.batch_size, d_rng, device=self.device)
        noise = self.policy.begin_step(y_d, game_record=self.pen_fn.regularizer.record, execution_limit=self.total_steps)
        self.precision.set_input_noise_std(noise.input_sigma)
        self.G.eval()
        self.D.train()
        with torch.no_grad():
            z_d, _ = self.prior.sample(self.batch_size, generator=p_d_lat, noise_generator=p_d_kn)
            self.policy.observe_support(z_d)
            x_fake_d = self.G(torch.cat((c_d, z_d), dim=-1))
        self.policy.observe_critic_pair(y_d, x_fake_d)
        self.opt_d.zero_grad(set_to_none=True)
        d_real = self.precision.call_critic(y_d, c_d)
        d_fake = self.precision.call_critic(x_fake_d, c_d)
        dl = self.loss_fn.d_loss(d_real, d_fake)
        with self.streams.fork("noise", component=f"{self.arm_id}_pen", purpose="critic", device=self.device):
            pen = self.pen_fn(self.precision.critic_wrapper, y_d, x_fake_d, c_d)
        self.policy.before_critic_backward()
        (dl + pen).backward()
        self.opt_d.step()
        self.policy.after_critic_step()

        _, c_g, y_g = self.law.sample_batch(self.batch_size, g_rng, device=self.device)
        with critic_g_step_mode(self.D, restore_training=False):
            self.G.train()
            z_g, idx_g = self.prior.sample(self.batch_size, generator=p_g_lat, noise_generator=p_g_kn)
            self.policy.observe_sampled_rows(idx_g)
            x_fake_g = self.precision.call_generator(self.G, torch.cat((c_g, z_g), dim=-1), in_training_step=True)
            if hasattr(self.opt_g, "bind_origin_sample"):
                self.opt_g.bind_origin_sample(x_fake_g)
            d_fake_g = self.precision.call_critic(x_fake_g, c_g)
            d_real_g = self.precision.call_critic(y_g, c_g).detach()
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

        bank = getattr(self.opt_d.record, "cond_fiber_bank", None)
        strata = len(bank.strata) if (bank is not None and hasattr(bank, "strata")) else 0
        self.max_strata_seen = max(self.max_strata_seen, int(strata))
        return {
            "d_loss": float(dl.detach().item()),
            "g_loss": float(gl.detach().item()),
            "penalty": float(pen.detach().item()),
            "strata_count": float(strata),
        }

    @torch.no_grad()
    def evaluate(self, *, n_z_per_c: int = 128) -> tuple[dict[str, Any], dict[str, Any]]:
        was_g = self.G.training
        self.G.eval()
        try:
            eval_z_rng = self.streams.generator(
                "eval", component=f"{self.arm_id}_eval_z", purpose="latent", device=self.device
            )
            eval_k_rng = self.streams.generator(
                "eval", component=f"{self.arm_id}_eval_k", purpose="kernel", device=self.device
            )
            n_c = int(self.c_eval.shape[0])
            n_z = int(n_z_per_c)
            z_all, _ = self.prior.sample(n_c * n_z, generator=eval_z_rng, noise_generator=eval_k_rng)
            c_rep = self.c_eval.unsqueeze(1).expand(n_c, n_z, self.d_c).reshape(n_c * n_z, self.d_c)
            x_pred = self.G(torch.cat((c_rep, z_all), dim=-1))
            pred_4d = (x_pred @ self.law.q_x).reshape(n_c, n_z, 4)
            x_fake_first = x_pred.reshape(n_c, n_z, self.d_x)[:, 0, :]
        finally:
            self.G.train(was_g)

        slope_med = exact_critic_slope_median(
            self.D, self.y_eval, x_fake_first, c_a=self.c_eval, c_b=self.c_eval, max_samples=32
        )
        scored = score_4a_fiber(pred_4d, self.drift_eval, self.tail_indices, critic_slope_med=slope_med)
        telem = collect_mechanism_telemetry(
            self.opt_g,
            self.opt_d,
            t1c_monitor=self.t1c_monitor,
            extra={
                "subexp": "4A",
                "has_cont_cond": True,
                "d_c": self.d_c,
                "d_x": self.d_x,
                "max_bank_dc": int(_MAX_BANK_DC),
                "max_bank_dx": int(_MAX_BANK_DX),
                "max_strata_seen": int(self.max_strata_seen),
                "full_ambient_c": bool(self.spec["full_ambient_c"]),
                "critic_slope_med": float(slope_med),
            },
        )
        return scored, telem

    def state_dict(self) -> dict[str, Any]:
        return deepcopy(
            {
                "arm_id": self.arm_id,
                "completed_steps": self.completed_steps,
                "max_strata_seen": self.max_strata_seen,
                "G": self.G.state_dict(),
                "D": self.D.state_dict(),
                "prior": self.prior.state_dict(),
                "opt_g": self.opt_g.state_dict(),
                "opt_d": self.opt_d.state_dict(),
                "policy": self.policy.state_dict(),
                "streams": self.streams.state_dict(),
                "loss_t1c": self.loss_fn.t1c.state_dict() if hasattr(self.loss_fn, "t1c") else None,
                "loss_t1c_ell_py": bool(getattr(self.loss_fn.t1c, "_ell_init_py", False)) if hasattr(self.loss_fn, "t1c") else False,
                **self.recipe.prior_regularizer_checkpoint(self.prior_reg),
            }
        )

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.completed_steps = int(state["completed_steps"])
        self.max_strata_seen = int(state["max_strata_seen"])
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
        return {
            "g_w0": self.G.net[0].weight,
            "d_w0": self.D.net[0].weight,
            "prior_z": self.prior.z,
            "step_scale": torch.tensor([float(getattr(self.opt_d.record, "_step_scale", 1.0))]),
        }


class Exp4BFixture:
    """Checkpointable public-components training fixture for one Exp 4B arm (with live ``D(x, c)``)."""

    def __init__(
        self,
        arm_id: str,
        *,
        device: torch.device,
        seed: int = PROTOCOL_SEED,
        total_steps: int = 800,
        recipe_name: str = "unified_v20",
        n_eval_c: int = 32,
    ) -> None:
        self.arm_id = arm_id
        self.spec = dict(ARM_SPECS[arm_id])
        self.device = device
        self.seed = int(seed)
        self.total_steps = int(total_steps)
        self.dim = int(self.spec["dim"])
        self.batch_size = int(self.spec["batch_size"])
        self.mode = str(self.spec["mode"])
        self.carrier_scale = float(self.spec["carrier_scale"])
        self.use_random_z = bool(self.spec["use_random_z"])
        self.target_kind = str(self.spec["target_kind"])
        self.zero_init_up = bool(self.spec["zero_init_up"])
        self.z_dim = 4
        self.num_particles = 16

        self.streams = NamedStreams(self.seed, device=self.device)
        self.law = _DeterministicEditLaw4B(
            self.dim, target_kind=self.target_kind, streams=self.streams, device=self.device
        )
        self.recipe, self.is_diag = make_stock_unified_v20(
            z_dim=self.z_dim,
            num_particles=self.num_particles,
            batch_size=self.batch_size,
            total_steps=self.total_steps,
            prior_kind="mog",
            standardize=False,
            recipe_name=recipe_name,
        )
        out_scale = 1.0 if self.zero_init_up else self.law.alpha_snr
        self.G = _DirectPriorToyAdapter(
            dim=self.dim, z_dim=self.z_dim, proj_dim=16, hidden_dim=32, rank=16, out_scale=out_scale
        )
        self.D = _CondMLPCritic(self.dim, self.dim, hidden_dim=128)
        self.init_g = init_module_deterministic(
            self.G,
            streams=self.streams,
            tag=f"{arm_id}_G",
            device=self.device,
            zero_init_param_names=("up.weight",) if self.zero_init_up else (),
        )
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
        self.completed_steps = 0

        eval_rng = self.streams.generator("eval", component=f"{arm_id}_panel", purpose="contexts", device=self.device)
        self.c_eval, self.delta_eval = self.law.sample_batch(int(n_eval_c), eval_rng, device=self.device)
        self.init_z_spread_rms = self._measure_init_z_spread()

    @torch.no_grad()
    def _measure_init_z_spread(self) -> float:
        was_g = self.G.training
        self.G.eval()
        try:
            z_rng = self.streams.generator("eval", component=f"{self.arm_id}_init_z", purpose="latent", device=self.device)
            k_rng = self.streams.generator("eval", component=f"{self.arm_id}_init_k", purpose="kernel", device=self.device)
            n_z = 16
            if self.use_random_z:
                z_ev, _ = self.prior.sample(n_z, generator=z_rng, noise_generator=k_rng)
            else:
                z_ev = torch.zeros((n_z, self.z_dim), device=self.device, dtype=torch.float32)
            c0 = self.c_eval[0:1].expand(n_z, -1)
            preds = self.G(torch.cat((c0, z_ev), dim=-1))
            centered = preds - preds.mean(dim=0, keepdim=True)
            return float(centered.pow(2).mean().sqrt().item())
        finally:
            self.G.train(was_g)

    def _to_x(self, c: torch.Tensor, delta_tensor: torch.Tensor) -> torch.Tensor:
        if self.mode == "direct":
            return (c * self.carrier_scale) + delta_tensor
        return delta_tensor

    def step(self) -> dict[str, float]:
        d_rng = self.streams.generator("data", component=f"{self.arm_id}_d", purpose="batches", device=self.device)
        g_rng = self.streams.generator("data", component=f"{self.arm_id}_g", purpose="batches", device=self.device)
        p_d_lat = self.streams.generator("prior", component=f"{self.arm_id}_d", purpose="latent", device=self.device)
        p_d_kn = self.streams.generator("noise", component=f"{self.arm_id}_d", purpose="kernel", device=self.device)
        p_g_lat = self.streams.generator("prior", component=f"{self.arm_id}_g", purpose="latent", device=self.device)
        p_g_kn = self.streams.generator("noise", component=f"{self.arm_id}_g", purpose="kernel", device=self.device)

        c_d, d_true_d = self.law.sample_batch(self.batch_size, d_rng, device=self.device)
        x_real_d = self._to_x(c_d, d_true_d)
        noise = self.policy.begin_step(
            x_real_d, game_record=self.pen_fn.regularizer.record, execution_limit=self.total_steps
        )
        self.precision.set_input_noise_std(noise.input_sigma)
        self.G.eval()
        self.D.train()
        with torch.no_grad():
            if self.use_random_z:
                z_d, _ = self.prior.sample(self.batch_size, generator=p_d_lat, noise_generator=p_d_kn)
            else:
                z_d = torch.zeros((self.batch_size, self.z_dim), device=self.device, dtype=torch.float32)
            self.policy.observe_support(z_d)
            pred_d = self.G(torch.cat((c_d, z_d), dim=-1))
            x_fake_d = self._to_x(c_d, pred_d)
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

        c_g, d_true_g = self.law.sample_batch(self.batch_size, g_rng, device=self.device)
        x_real_g = self._to_x(c_g, d_true_g)
        with critic_g_step_mode(self.D, restore_training=False):
            self.G.train()
            if self.use_random_z:
                z_g, idx_g = self.prior.sample(self.batch_size, generator=p_g_lat, noise_generator=p_g_kn)
            else:
                z_g = torch.zeros((self.batch_size, self.z_dim), device=self.device, dtype=torch.float32)
                idx_g = torch.zeros((self.batch_size,), device=self.device, dtype=torch.long)
            self.policy.observe_sampled_rows(idx_g)
            pred_g = self.precision.call_generator(self.G, torch.cat((c_g, z_g), dim=-1), in_training_step=True)
            x_fake_g = self._to_x(c_g, pred_g)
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
        return {
            "d_loss": float(dl.detach().item()),
            "g_loss": float(gl.detach().item()),
            "penalty": float(pen.detach().item()),
        }

    @torch.no_grad()
    def evaluate(self, *, n_z_per_c: int = 64) -> tuple[dict[str, Any], dict[str, Any]]:
        was_g = self.G.training
        self.G.eval()
        try:
            eval_z_rng = self.streams.generator(
                "eval", component=f"{self.arm_id}_eval_z", purpose="latent", device=self.device
            )
            eval_k_rng = self.streams.generator(
                "eval", component=f"{self.arm_id}_eval_k", purpose="kernel", device=self.device
            )
            n_c = int(self.c_eval.shape[0])
            n_z = int(n_z_per_c)
            if self.use_random_z:
                z_all, _ = self.prior.sample(n_c * n_z, generator=eval_z_rng, noise_generator=eval_k_rng)
            else:
                z_all = torch.zeros((n_c * n_z, self.z_dim), device=self.device, dtype=torch.float32)
            c_rep = self.c_eval.unsqueeze(1).expand(n_c, n_z, self.dim).reshape(n_c * n_z, self.dim)
            pred_d = self.G(torch.cat((c_rep, z_all), dim=-1)).reshape(n_c, n_z, self.dim)
            x_real_ev = self._to_x(self.c_eval, self.delta_eval)
            x_fake_ev = self._to_x(self.c_eval, pred_d[:, 0, :])
        finally:
            self.G.train(was_g)

        slope_med = exact_critic_slope_median(
            self.D, x_real_ev, x_fake_ev, c_a=self.c_eval, c_b=self.c_eval, max_samples=32
        )
        scored = score_4b_bipolar(pred_d, self.delta_eval, critic_slope_med=slope_med)
        telem = collect_mechanism_telemetry(
            self.opt_g,
            self.opt_d,
            t1c_monitor=self.t1c_monitor,
            extra={
                "subexp": "4B",
                "has_cont_cond": True,
                "mode": self.mode,
                "carrier_scale": float(self.carrier_scale),
                "batch_size": self.batch_size,
                "use_random_z": self.use_random_z,
                "target_kind": self.target_kind,
                "zero_init_up": self.zero_init_up,
                "init_z_spread_rms": float(self.init_z_spread_rms),
                "top1_var_share": float(scored["metrics"]["top1_var_share"]),
                "s1_over_s2": float(scored["metrics"]["s1_over_s2"]),
                "critic_slope_med": float(slope_med),
            },
        )
        return scored, telem

    def state_dict(self) -> dict[str, Any]:
        return deepcopy(
            {
                "arm_id": self.arm_id,
                "completed_steps": self.completed_steps,
                "init_z_spread_rms": self.init_z_spread_rms,
                "G": self.G.state_dict(),
                "D": self.D.state_dict(),
                "prior": self.prior.state_dict(),
                "opt_g": self.opt_g.state_dict(),
                "opt_d": self.opt_d.state_dict(),
                "policy": self.policy.state_dict(),
                "streams": self.streams.state_dict(),
                "loss_t1c": self.loss_fn.t1c.state_dict() if hasattr(self.loss_fn, "t1c") else None,
                "loss_t1c_ell_py": bool(getattr(self.loss_fn.t1c, "_ell_init_py", False)) if hasattr(self.loss_fn, "t1c") else False,
                **self.recipe.prior_regularizer_checkpoint(self.prior_reg),
            }
        )

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.completed_steps = int(state["completed_steps"])
        self.init_z_spread_rms = float(state["init_z_spread_rms"])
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
        return {
            "g_up": self.G.up.weight,
            "g_fc1": self.G.fc1.weight,
            "d_w0": self.D.net[0].weight,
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
    """Run Exp 4 (4A CondFiber Bank cap + 4B B=2 bipolar z-splitting) and return receipt."""
    _ = out_dir
    t0 = time.perf_counter()
    dev = resolve_device(device)
    selected = list(ARM_SPECS.keys()) if not arms else [a for a in arms if a in ARM_SPECS]
    if not selected:
        raise ValueError(f"no valid Exp 4 arms in {arms!r}; valid={list(ARM_SPECS)}")

    with deterministic_scope(seed=seed, device=dev):
        scorer_ctrl = exp4_scorer_controls(seed=seed)
        if not scorer_ctrl["all_matched"]:
            raise RuntimeError(f"Exp 4 scorer controls failed: {scorer_ctrl}")

        arm_results: dict[str, Any] = {}
        cohort_info: dict[str, Any] | None = None

        for arm_id in selected:
            ts = time.perf_counter()
            spec = ARM_SPECS[arm_id]
            subexp = str(spec["subexp"])
            if subexp == "4A":
                total_steps = 16 if smoke else 1600
                num_obs = 4 if smoke else 16
                min_stable = 2 if smoke else 3
                n_eval_c = 12 if smoke else 64
                n_z_eval = 16 if smoke else 128
                thresholds = THRESHOLDS_4A
                fix: Any = Exp4AFixture(
                    arm_id,
                    device=dev,
                    seed=seed,
                    total_steps=total_steps,
                    recipe_name=recipe_name,
                    n_eval_c=n_eval_c,
                )
            else:
                total_steps = 16 if smoke else 800
                num_obs = 4 if smoke else 16
                min_stable = 2 if smoke else 3
                n_eval_c = 8 if smoke else 32
                n_z_eval = 8 if smoke else 64
                thresholds = THRESHOLDS_4B
                fix = Exp4BFixture(
                    arm_id,
                    device=dev,
                    seed=seed,
                    total_steps=total_steps,
                    recipe_name=recipe_name,
                    n_eval_c=n_eval_c,
                )

            if cohort_info is None:
                cohort_info = runtime_cohort(dev, fix.recipe)

            sched = set(eval_schedule(total_steps, num_obs))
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
                    if subexp == "4A":
                        log_line(
                            f"[exp4A] arm={arm_id} step={step_idx}/{total_steps} "
                            f"nmse={scored['metrics']['cond_mean_nmse']:.4f} "
                            f"std_err={scored['metrics']['fiber_std_ratio_err']:.3f} "
                            f"tail_eig=[{scored['metrics']['tail_cov_eig_min']:.2f},{scored['metrics']['tail_cov_eig_max']:.2f}] "
                            f"strata={telem['strata_count']}"
                        )
                    else:
                        log_line(
                            f"[exp4B] arm={arm_id} step={step_idx}/{total_steps} "
                            f"z_ratio={scored['metrics']['spurious_z_spread_ratio']:.4f} "
                            f"orth={scored['metrics']['orth_z_spread_ratio']:.4f} "
                            f"err={scored['metrics']['rel_delta_l2_err']:.4f} "
                            f"slope={scored['metrics']['critic_slope_med']:.3f} ss={telem['step_scale']:.2f}"
                        )
            fix.t1c_monitor.close()
            grade = grade_sustained_observations(
                observations, thresholds, min_stable_checks=min_stable, total_steps=total_steps
            )
            arm_results[arm_id] = {
                "subexp": subexp,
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
                "recipe": fix.recipe.to_dict(),
                "init_info": {"G": fix.init_g, "D": fix.init_d},
                "precision": fix.precision.receipt(),
                "elapsed_seconds": round(time.perf_counter() - ts, 3),
            }

    prim_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] == "primary"}
    ctrl_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] in ("positive_control", "control")}
    diag_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] in ("diagnostic", "zero_z_control")}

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
        "4A": _suite_verdict(["4A_ctrl_8_16"], ["4A_hiDc_64_16", "4A_hiDx_8_512", "4A_hiBoth_64_512"]),
        "4B_const": _suite_verdict(
            ["4B_b16_randz_const"],
            ["4B_b2_randz_const", "4B_b2_randz_const_orth", "4B_b2_snr1_const"],
        ),
        "4B_nl": _suite_verdict(["4B_b16_randz_nl"], ["4B_b2_randz_nl", "4B_b2_snr1_nl"]),
    }

    if smoke:
        v_status = "SMOKE_OK"
        v_summary = f"smoke complete ({len(arm_results)} arms)"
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
