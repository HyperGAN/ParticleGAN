"""CPU-only coverage-capture probes for six ``unified_v20`` gaps observed in slider adapters.

These tests exercise the synthetic experiments in
``experiments/probe_unified_v20_slider_coverage.py`` to verify that each missing
coverage regime documented from ``HyperGAN/particle-sliders#697`` is cleanly,
deterministically, and quantitatively reproduced against unmodified upstream
``unified_v20``.

Scope: **requirement / coverage capture only** (zero core ``unified_v20`` solver
changes, zero GPU usage, zero Forge runs). Each test asserts both the active
positive control (where ``unified_v20`` works as designed) and the missing-coverage
arm (where the mechanism is currently bypassed or mismatched).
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


def test_exp1_high_snr_direct_fiber_falsely_locks_step_scale_015() -> None:
    """Exp 1: untrained direct high-SNR fiber triggers r_imq << 0.026 and locks step_scale=0.15."""
    res = run_exp1_false_convergence_step_scale(seed=0)
    direct = res["direct_high_snr"]
    residual = res["residual_control"]

    # Both arms have identical ~13.7x carrier-to-edit SNR and 100% untrained residual error.
    assert 12.0 <= direct["mean_pair_carrier_to_edit_ratio"] <= 15.5
    assert math.isclose(direct["mean_untrained_rel_delta_error"], 1.0, rel_tol=1e-4)
    assert math.isclose(residual["mean_untrained_rel_delta_error"], 1.0, rel_tol=1e-4)

    # Missing coverage: direct mode falsely reads convergence (r_imq << 0.026) and locks step_scale=0.15.
    assert direct["mean_r_imq_untrained"] < 0.01
    assert direct["first_lock_step"] is not None and 180 <= direct["first_lock_step"] <= 210
    assert math.isclose(direct["final_step_scale"], 0.15, abs_tol=1e-5)
    assert math.isclose(direct["critic_step_norm_ratio_final_over_initial"], 0.15, rel_tol=1e-3)

    # Positive control: matched residual mode stays unlocked at step_scale=1.0.
    assert residual["mean_r_imq_untrained"] > 0.25
    assert residual["first_lock_step"] is None
    assert math.isclose(residual["final_step_scale"], 1.0, abs_tol=1e-6)
    assert math.isclose(residual["critic_step_norm_ratio_final_over_initial"], 1.0, rel_tol=1e-5)


def test_exp2_law23_ada_anti_memorization_bypassed_on_cont_cond() -> None:
    """Exp 2: has_cont_cond=True skips observe_margin_and_scale, leaving p_mem=0 during memorization."""
    res = run_exp2_ada_bypass_cont_cond(seed=0)
    uncond = res["unconditioned_control"]
    cont = res["continuous_conditioned"]

    # Positive control: unconditioned critic activates Law 2.3 ADA + Stage-2 R1 gate.
    assert uncond["empirical_sign_accuracy_rt"] >= 0.9
    assert uncond["margin_initialized"] is True
    assert uncond["ema_rt"] > 0.5
    assert uncond["p_mem"] > 0.5
    assert uncond["stage2_r1_gate"] > 0.5

    # Missing coverage: continuous-conditioned critic memorizes even harder yet ADA stays dead.
    assert cont["empirical_logit_gap"] > uncond["empirical_logit_gap"]
    assert cont["empirical_sign_accuracy_rt"] >= 0.9
    assert cont["margin_initialized"] is False
    assert cont["ema_margin"] == 0.0
    assert cont["ema_rt"] == 0.0
    assert cont["p_mem"] == 0.0
    assert cont["stage2_r1_gate"] == 0.0


def test_exp3_law24_etc_bypassed_at_small_batch_and_cont_cond() -> None:
    """Exp 3: prepare_step_etc is a 100% no-op at B=2..4 and under continuous conditioning."""
    res = run_exp3_etc_bypass_small_batch_and_cont_cond(seed=0)
    ctrl = res["control_b8_uncond"]
    b2 = res["small_batch_b2"]
    b4 = res["small_batch_b4"]
    cont = res["cont_cond_b8"]

    # Positive control: B=8 unconditioned activates ETC and perturbs critic logits.
    assert ctrl["etc_active"] is True
    assert ctrl["etc_eff_rho"] > 0.1
    assert ctrl["max_logit_perturbation"] > 1e-4

    # Missing coverage: B=2, B=4, and B=8 continuous-conditioned are 100% no-ops.
    for arm in (b2, b4, cont):
        assert arm["etc_active"] is False
        assert arm["etc_eff_rho"] == 0.0
        assert arm["max_logit_perturbation"] == 0.0
    assert cont["p_mem"] == 0.0


def test_exp4_cond_fiber_bank_bypass_and_b2_bipolar_split() -> None:
    """Exp 4: CondFiber Bank disables above (32, 256) and B=2 cond_ot drives 1D bipolar z-splitting."""
    res = run_exp4_cond_fiber_bank_and_b2_bipolar_split(seed=0)

    # Part 4A: CondFiber Bank dimension caps (d_c <= 32, dim <= 256).
    bank = res["bank_dimension_caps"]
    assert bank["low_d_within_caps"]["strata_count"] >= 1
    assert bank["high_dc_exceeds_32"]["strata_count"] == 0
    assert bank["high_dx_exceeds_256"]["strata_count"] == 0
    assert bank["high_both_fiber_regime"]["strata_count"] == 0

    # Part 4B.1: B=2 direct mode has near-zero orthogonal restoring force vs B=16 and residual B=2.
    grad = res["b2_orth_restoring_gradient"]
    assert abs(grad["direct_b2"]["mean_cos_step_to_orth"]) < 0.05
    assert grad["direct_b16"]["mean_cos_step_to_orth"] < grad["direct_b2"]["mean_cos_step_to_orth"]
    assert grad["b16_over_b2_ratio"] > 2.0
    assert grad["residual_b2"]["mean_cos_step_to_orth"] < -0.20
    assert grad["residual_over_direct_b2_ratio"] > 8.0

    # Part 4B.2: On a deterministic target (true Var(y|c)=0), B=2 loss_imq pushes random z apart
    # along a dominant 1D off-manifold bipolar axis, while z=0 control has zero spread.
    split = res["deterministic_target_bipolar_split"]
    rand_z = split["random_z_b2"]
    zero_z = split["noprior_zero_z_control"]
    assert rand_z["init_z_spread_rms"] == 0.0
    assert rand_z["final_z_spread_rms"] > 0.01
    assert rand_z["final_orth_z_rms"] > 0.008
    assert rand_z["final_top1_var_share"] > 0.50
    assert rand_z["final_s1_over_s2"] > 1.3
    assert zero_z["final_z_spread_rms"] < 1e-6
    assert zero_z["final_orth_z_rms"] < 1e-6


def test_exp5_law4_secant_trust_and_thermal_bypass() -> None:
    """Exp 5: is_cond_fiber=True disables secant trust + thermal cooling; hook adapters never cache probes."""
    res = run_exp5_secant_trust_and_thermal_bypass(seed=0)
    ctrl = res["uncond_direct_control"]
    cf = res["cond_fiber_bypass"]
    hk = res["hook_injected_uncond_bypass"]

    # Positive control: unconditioned direct generator consumes probes, lowers ema_func_gain, and cools thermally.
    assert ctrl["is_cond_fiber"] is False
    assert ctrl["probe_cache_populated"] is True
    assert ctrl["probes_consumed_steps_2_to_6"] == 5
    assert ctrl["min_step_gain_steps_2_to_6"] < 0.5
    assert ctrl["ema_func_gain"] < 0.5
    assert ctrl["thermal_scale_near_equilibrium"] < 0.1

    # Missing coverage 5a: is_cond_fiber=True disables secant probe consumption and thermal cooling.
    assert cf["is_cond_fiber"] is True
    assert cf["probe_cache_populated"] is True
    assert cf["probes_consumed_steps_2_to_6"] == 0
    assert cf["min_step_gain_steps_2_to_6"] == 1.0
    assert cf["ema_func_gain"] == 1.0
    assert cf["thermal_scale_near_equilibrium"] == 1.0

    # Missing coverage 5b: hook-injected adapter never fires _attach_unified_v20_generator_hook even unconditioned.
    assert hk["is_cond_fiber"] is False
    assert hk["probe_cache_populated"] is False
    assert hk["probes_consumed_steps_2_to_6"] == 0
    assert hk["min_step_gain_steps_2_to_6"] == 1.0
    assert hk["ema_func_gain"] == 1.0


def test_exp6_law4_polar_lora_vs_conv3x3_aspect_ratio_mismatch() -> None:
    """Exp 6: tall LoRA (2048, 16) outpaces 3x3 Conv2d critic by ~16x at d_lr_mult=1.5."""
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
