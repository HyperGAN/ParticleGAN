"""CPU-only coverage-verification probes for six ``unified_v20`` slider-adapter regimes.

These tests exercise the synthetic experiments in
``experiments/probe_unified_v20_slider_coverage.py`` to verify that:

- Confirmed Gaps 1–5 from ``HyperGAN/particle-sliders#697`` are closed by fixed
  ``unified_v20`` (while every positive control retains its expected behavior).
- Gap 6's kinematic Polar Express aspect-ratio measurement remains intact and
  unmodified, since full end-to-end training in
  ``experiments/slider_laws/exp6_polar_lora.py`` falsified the claim that this
  single-step ratio breaks Law 4 under stock ``unified_v20``.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys

from experiments.probe_unified_v20_slider_coverage import (
    run_exp1_false_convergence_step_scale,
    run_exp2_ada_bypass_cont_cond,
    run_exp3_etc_bypass_small_batch_and_cont_cond,
    run_exp4_cond_fiber_bank_and_b2_bipolar_split,
    run_exp5_secant_trust_and_thermal_bypass,
    run_exp6_lora_vs_conv_polar_aspect_mismatch,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_exp1_high_snr_direct_fiber_avoids_false_step_scale_lock() -> None:
    """Exp 1: untrained direct high-SNR fiber matches residual control and stays unlocked at step_scale=1.0."""
    res = run_exp1_false_convergence_step_scale(seed=0)
    direct = res["direct_high_snr"]
    residual = res["residual_control"]

    # Both arms have identical ~13.7x carrier-to-edit SNR and 100% untrained residual error.
    assert 12.0 <= direct["mean_pair_carrier_to_edit_ratio"] <= 15.5
    assert math.isclose(direct["mean_untrained_rel_delta_error"], 1.0, rel_tol=1e-4)
    assert math.isclose(residual["mean_untrained_rel_delta_error"], 1.0, rel_tol=1e-4)

    # Fixed unified_v20: direct high-SNR fiber matches residual control with zero false lockdown.
    assert direct["mean_r_imq_untrained"] > 0.25
    assert math.isclose(direct["mean_r_imq_untrained"], residual["mean_r_imq_untrained"], rel_tol=1e-2)
    assert direct["first_lock_step"] is None
    assert math.isclose(direct["final_step_scale"], 1.0, abs_tol=1e-6)
    assert math.isclose(direct["critic_step_norm_ratio_final_over_initial"], 1.0, rel_tol=1e-5)

    # Positive control: matched residual mode stays unlocked at step_scale=1.0.
    assert residual["mean_r_imq_untrained"] > 0.25
    assert residual["first_lock_step"] is None
    assert math.isclose(residual["final_step_scale"], 1.0, abs_tol=1e-6)
    assert math.isclose(residual["critic_step_norm_ratio_final_over_initial"], 1.0, rel_tol=1e-5)


def test_exp2_law23_ada_anti_memorization_active_on_cont_cond() -> None:
    """Exp 2: has_cont_cond=True activates observe_margin_and_scale, p_mem, and Stage-2 R1 during memorization."""
    res = run_exp2_ada_bypass_cont_cond(seed=0)
    uncond = res["unconditioned_control"]
    cont = res["continuous_conditioned"]

    # Positive control: unconditioned critic activates Law 2.3 ADA + Stage-2 R1 gate.
    assert uncond["empirical_sign_accuracy_rt"] >= 0.9
    assert uncond["margin_initialized"] is True
    assert uncond["ema_rt"] > 0.5
    assert uncond["p_mem"] > 0.5
    assert uncond["stage2_r1_gate"] > 0.5

    # Fixed unified_v20: continuous-conditioned critic also activates Law 2.3 ADA + Stage-2 R1.
    assert cont["empirical_logit_gap"] > uncond["empirical_logit_gap"]
    assert cont["empirical_sign_accuracy_rt"] >= 0.9
    assert cont["margin_initialized"] is True
    assert cont["ema_margin"] > 0.0
    assert cont["ema_rt"] > 0.5
    assert cont["p_mem"] > 0.5
    assert cont["stage2_r1_gate"] > 0.5


def test_exp3_law24_etc_active_at_small_batch_and_cont_cond() -> None:
    """Exp 3: prepare_step_etc activates at B=2, B=4 (via cross-batch ring) and under continuous conditioning."""
    res = run_exp3_etc_bypass_small_batch_and_cont_cond(seed=0)
    ctrl = res["control_b8_uncond"]
    b2 = res["small_batch_b2"]
    b4 = res["small_batch_b4"]
    cont = res["cont_cond_b8"]

    # Step 1 safety: B < 6 stays inactive before _etc_ring has accumulated >= 6 samples.
    assert ctrl["first_step_etc_active"] is True
    assert b2["first_step_etc_active"] is False
    assert b4["first_step_etc_active"] is False

    # Fixed unified_v20: all three unconditioned arms (B=8, B=2, B=4) activate ETC and
    # measurably perturb critic logits once _etc_ring has >= 6 samples.
    for arm in (ctrl, b2, b4):
        assert arm["etc_active"] is True
        assert arm["etc_eff_rho"] > 0.1
        assert arm["max_logit_perturbation"] > 1e-4

    # Continuous-conditioned arm: Law 2.3 ADA now raises p_mem > 0.5 and prepare_step_etc
    # activates (etc_eff_rho > 0.1), while the ETC pre-hook preserves its len(args) == 1
    # cross-c fiber-mixing guard on 2-arg D(x, c) calls.
    assert cont["p_mem"] > 0.5
    assert cont["etc_active"] is True
    assert cont["etc_eff_rho"] > 0.1
    assert cont["max_logit_perturbation"] == 0.0


def test_exp4_cond_fiber_dual_bank_and_b2_psd_restoring_pull() -> None:
    """Exp 4: Dual CondFiber Bank activates above (32, 256) and B=2 PSD CMMD suppresses bipolar z-splitting."""
    res = run_exp4_cond_fiber_bank_and_b2_bipolar_split(seed=0)

    # Part 4A: Low-D primal mode and high-D Dual/Ring mode both populate strata.
    bank = res["bank_dimension_caps"]
    assert bank["low_d_within_caps"]["strata_count"] >= 1
    assert bank["low_d_within_caps"]["mode"] == "primal"
    for label in ("high_dc_exceeds_32", "high_dx_exceeds_256", "high_both_fiber_regime"):
        assert bank[label]["strata_count"] >= 1
        assert bank[label]["mode"] == "dual"

    # Part 4B.1: B=2 direct mode achieves strong, carrier- and batch-invariant orthogonal restoring pull.
    grad = res["b2_orth_restoring_gradient"]
    assert grad["direct_b2"]["mean_cos_step_to_orth"] < -0.50
    assert grad["direct_b16"]["mean_cos_step_to_orth"] < -0.50
    assert grad["residual_b2"]["mean_cos_step_to_orth"] < -0.50
    assert 0.85 <= grad["b16_over_b2_ratio"] <= 1.15
    assert 0.85 <= grad["residual_over_direct_b2_ratio"] <= 1.15

    # Part 4B.2: On a deterministic target (true Var(y|c)=0), Dual Bank + PSD CMMD suppresses
    # off-manifold orthogonal z-splitting while converging accurately on the edit.
    split = res["deterministic_target_bipolar_split"]
    rand_z = split["random_z_b2"]
    zero_z = split["noprior_zero_z_control"]
    assert rand_z["strata_count"] >= 1
    assert rand_z["init_z_spread_rms"] == 0.0
    assert rand_z["final_orth_z_rms"] < 0.005
    assert rand_z["final_rel_delta_error"] < 0.30
    assert zero_z["strata_count"] >= 1
    assert zero_z["final_z_spread_rms"] < 1e-6
    assert zero_z["final_orth_z_rms"] < 1e-6
    assert zero_z["final_rel_delta_error"] < 0.65


def test_exp5_law4_secant_trust_and_thermal_active() -> None:
    """Exp 5: secant trust band + thermal cooling stay active on cond fibers and hook-injected adapters."""
    res = run_exp5_secant_trust_and_thermal_bypass(seed=0)
    ctrl = res["uncond_direct_control"]
    cf = res["cond_fiber_bypass"]
    hk = res["hook_injected_uncond_bypass"]

    assert ctrl["is_cond_fiber"] is False
    assert cf["is_cond_fiber"] is True
    assert hk["is_cond_fiber"] is False

    # Fixed unified_v20: all three arms populate probe caches, consume 5/5 secant probes,
    # damp stiff steps via ema_func_gain < 0.5, and cool thermally near equilibrium.
    for arm in (ctrl, cf, hk):
        assert arm["probe_cache_populated"] is True
        assert arm["probes_consumed_steps_2_to_6"] == 5
        assert arm["min_step_gain_steps_2_to_6"] < 0.5
        assert arm["ema_func_gain"] < 0.5
        assert arm["thermal_scale_near_equilibrium"] < 0.1


def test_exp6_law4_polar_lora_vs_conv3x3_kinematic_ratio_untouched() -> None:
    """Exp 6: kinematic Polar Express ratio remains untouched (Gap 6 falsified in E2E training)."""
    res = run_exp6_lora_vs_conv_polar_aspect_mismatch(seed=0)
    single = res["single_step_spectral_ratio"]
    dilemma = res["uniform_lr_dilemma"]

    # Part 6A: exact single-step spectral-step gap (~16x for ar_d=2.0, ~22.6x for ar_d=1.0).
    assert math.isclose(single["theoretical_gap_ar2"], 16.0, rel_tol=1e-6)
    assert 14.5 <= single["spectral_gap_lora_over_conv_ar2"] <= 18.0
    assert 20.5 <= single["spectral_gap_lora_over_conv_ar1"] <= 25.5

    # Part 6B: uniform 0.1x LR scaling tames tall up.weight (~10x) but puts 3x3 Conv2d critic to sleep,
    # while decoupled d_lr_mult=16.0 wakes the critic back up at the same tame up.weight scale.
    stock = dilemma["stock_1x"]
    unif = dilemma["uniform_01x"]
    decoup = dilemma["decoupled_d_mult_16x"]

    assert stock["lora_up_frob"] > unif["lora_up_frob"] * 8.0
    assert unif["mean_conv_rel_weight_move"] < 0.025
    assert unif["probe_logit_gap_real_vs_neutral"] < 0.02
    assert math.isclose(decoup["lora_up_frob"], unif["lora_up_frob"], rel_tol=0.10)
    assert decoup["mean_conv_rel_weight_move"] > unif["mean_conv_rel_weight_move"] * 8.0
    assert decoup["probe_logit_gap_real_vs_neutral"] > unif["probe_logit_gap_real_vs_neutral"] * 20.0


def test_probe_cli_deterministic_and_writes_json(tmp_path: Path) -> None:
    """CLI runs cleanly on CPU, writes structured JSON, and is deterministic at seed=0."""
    out_a = tmp_path / "run_a.json"
    out_b = tmp_path / "run_b.json"
    script = REPO_ROOT / "experiments/probe_unified_v20_slider_coverage.py"

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    for out_path in (out_a, out_b):
        proc = subprocess.run(
            [sys.executable, str(script), "--seed", "0", "--only", "exp3", "exp6", "--out", str(out_path)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "[Exp3]" in proc.stdout
        assert "[Exp6]" in proc.stdout

    doc_a = json.loads(out_a.read_text(encoding="utf-8"))
    doc_b = json.loads(out_b.read_text(encoding="utf-8"))
    assert doc_a["results"] == doc_b["results"]
