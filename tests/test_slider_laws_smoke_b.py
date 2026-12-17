"""CPU-only smoke, scorer-control, telemetry, determinism, and checkpoint tests for Exp 4–7."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from experiments.forge.rng import NamedStreams
from experiments.slider_laws.common import (
    PROTOCOL_SEED,
    SCHEMA_VERSION,
    deterministic_scope,
    verify_checkpoint_continuation,
)
from experiments.slider_laws.exp4_bank_bipolar import (
    Exp4AFixture,
    Exp4BFixture,
    exp4_scorer_controls,
    run_experiment as run_exp4,
)
from experiments.slider_laws.exp5_secant_thermal import (
    Exp5ArmFixture,
    exp5_scorer_controls,
    run_experiment as run_exp5,
)
from experiments.slider_laws.exp6_polar_lora import (
    Exp6ArmFixture,
    _DiffuseSpatial4ModeLaw,
    exp6_scorer_controls,
    preflight_spatial_contrast,
    run_experiment as run_exp6,
)
from experiments.slider_laws.exp7_combined_slider import (
    Exp7ArmFixture,
    exp7_scorer_controls,
    run_experiment as run_exp7,
)
from experiments.slider_laws.run import main as run_cli_main


def _assert_stock_unified_v20(recipe_dict: dict) -> None:
    assert math.isclose(float(recipe_dict["lr"]), 0.014, rel_tol=1e-6)
    assert math.isclose(float(recipe_dict["d_lr_mult"]), 1.5, rel_tol=1e-6)
    assert math.isclose(float(recipe_dict["optimizer_smoothing"]), 0.0061, rel_tol=1e-6)
    assert recipe_dict["rhbi_conditional_fibre"] == "slack"
    assert math.isclose(float(recipe_dict["rhbi_cond_ot_weight"]), 1.5, rel_tol=1e-6)


@pytest.mark.parametrize(
    ("name", "ctrl_fn"),
    [
        ("exp4", exp4_scorer_controls),
        ("exp5", exp5_scorer_controls),
        ("exp6", exp6_scorer_controls),
        ("exp7", exp7_scorer_controls),
    ],
)
def test_scorer_controls_oracle_pass_and_destructive_fail(name: str, ctrl_fn) -> None:
    """Every Exp 4–7 scorer must pass oracle inputs and fail all destructive inputs."""
    with deterministic_scope(PROTOCOL_SEED, "cpu"):
        res = ctrl_fn(seed=PROTOCOL_SEED)
    assert res["all_matched"] is True, f"{name} scorer controls failed: {res}"
    controls = res["controls"]
    assert any(v["expected_pass"] is True and v["passed"] is True for v in controls.values())
    assert any(v["expected_pass"] is False and v["passed"] is False for v in controls.values())


def test_exp6_spatial_contrast_preflight_is_pure_adversarial() -> None:
    """Exp 6 diffuse 4-mode [32,8,8] target must satisfy compute_spatial_contrast_confidence < 0.05."""
    with deterministic_scope(PROTOCOL_SEED, "cpu"):
        streams = NamedStreams(PROTOCOL_SEED, device="cpu")
        law = _DiffuseSpatial4ModeLaw(streams=streams, device=torch.device("cpu"))
        pre = preflight_spatial_contrast(law, seed=PROTOCOL_SEED)
    assert pre["passed"] is True
    assert pre["max_spatial_contrast_confidence"] < 0.05


def test_exp4_smoke_mechanism_telemetry_and_stock_recipe() -> None:
    """Exp 4 smoke verifies 4A bank dim-cap strata & 4B live-critic zero-init telemetry on unified_v21."""
    res = run_exp4(
        device="cpu",
        seed=PROTOCOL_SEED,
        smoke=True,
        recipe_name="unified_v21",
        arms=[
            "4A_ctrl_8_16",
            "4A_hiDc_64_16",
            "4A_hiDx_8_512",
            "4A_hiBoth_64_512",
            "4B_b16_randz_const",
            "4B_b2_zeroz_const",
            "4B_b2_randz_const",
            "4B_b2_snr1_const",
            "4B_b2_randz_nl",
        ],
    )
    assert res["schema_version"] == SCHEMA_VERSION
    assert res["verdict"]["status"] == "SMOKE_OK"
    assert res["scorer_controls"]["all_matched"] is True

    arms = res["arms"]
    for arm_id, arm_doc in arms.items():
        _assert_stock_unified_v20(arm_doc["recipe"])
        assert arm_doc["final_metrics"]["finite_fraction"] == 1.0, arm_id
        assert arm_doc["telemetry"]["critic_slope_med"] > 0.0, arm_id

    # Part 4A Dual Bank telemetry: both low-D and high-D (d_c=64, d_x=512) now populate strata.
    assert arms["4A_ctrl_8_16"]["telemetry"]["strata_count"] >= 1
    assert arms["4A_hiDc_64_16"]["telemetry"]["strata_count"] >= 1
    assert arms["4A_hiDx_8_512"]["telemetry"]["strata_count"] >= 1
    assert arms["4A_hiBoth_64_512"]["telemetry"]["strata_count"] >= 1

    # Part 4B zero-init & zero-z controls.
    assert arms["4B_b2_randz_const"]["telemetry"]["init_z_spread_rms"] == 0.0
    assert arms["4B_b2_randz_const"]["init_info"]["G"]["cohort_kind"] == "declared_zero_init"
    assert arms["4B_b2_zeroz_const"]["final_metrics"]["spurious_z_spread_ratio"] < 1e-6


def test_exp5_smoke_secant_and_thermal_mechanism_isolation() -> None:
    """Exp 5 smoke verifies exact secant probe consumption, allow_multi_input, and hook isolation on unified_v21."""
    res = run_exp5(device="cpu", seed=PROTOCOL_SEED, smoke=True, recipe_name="unified_v21")
    assert res["verdict"]["status"] == "SMOKE_OK"
    assert res["scorer_controls"]["all_matched"] is True

    arms = res["arms"]
    for arm_id, arm_doc in arms.items():
        _assert_stock_unified_v20(arm_doc["recipe"])
        assert arm_doc["final_metrics"]["finite_fraction"] == 1.0, arm_id

    # Unconditioned direct & wrapped backbone MUST populate cache and consume secant probes.
    for active_arm in ("5_ctrl_uncond", "5B_wrapped"):
        t = arms[active_arm]["telemetry"]
        assert t["probe_cache_ever_populated"] is True, active_arm
        assert t["probes_consumed_total"] > 0, active_arm
        assert t["min_ema_func_gain"] < 1.0, active_arm

    # Ablation diagnostic cohort disables secant probes.
    assert arms["5_ablation_no_secant"]["is_diagnostic_cohort"] is True
    assert arms["5_ablation_no_secant"]["telemetry"]["probes_consumed_total"] == 0

    # 5A_cond1arg & 5A_cond2arg both populate probe cache and consume secant probes on is_cond_fiber=True.
    t_1arg = arms["5A_cond1arg"]["telemetry"]
    assert t_1arg["t1c_cond_initialized"] is True
    assert t_1arg["probe_cache_ever_populated"] is True
    assert t_1arg["probes_consumed_total"] > 0

    t_2arg = arms["5A_cond2arg"]["telemetry"]
    assert t_2arg["t1c_cond_initialized"] is True
    assert t_2arg["probe_cache_ever_populated"] is True
    assert t_2arg["probes_consumed_total"] > 0

    # 5B_hook consumes secant probes automatically via leaf-submodule fallback even when adapter.forward() is bypassed.
    t_hook = arms["5B_hook"]["telemetry"]
    assert t_hook["has_cont_cond"] is False
    assert t_hook["probe_cache_ever_populated"] is True
    assert t_hook["probes_consumed_total"] > 0

    # Both 5A_thermal_ctrl and conditional 5A_thermal now initialize the thermal channel.
    assert arms["5A_thermal_ctrl"]["telemetry"]["t1c_thermal_initialized"] is True
    assert arms["5A_thermal"]["telemetry"]["t1c_thermal_initialized"] is True
    assert set(res["verdict"]["sub_verdicts"].keys()) == {"5A_cond", "5B_hook", "5A_thermal"}

    # Verify 5B_wrapped and 5B_hook start from bit-for-bit identical frozen backbone + adapter + forward function.
    dev = torch.device("cpu")
    with deterministic_scope(PROTOCOL_SEED, dev):
        f_wrap = Exp5ArmFixture("5B_wrapped", device=dev, seed=0, total_steps=8, recipe_name="unified_v21")
        f_hook = Exp5ArmFixture("5B_hook", device=dev, seed=0, total_steps=8, recipe_name="unified_v21")
        assert f_wrap.backbone is not None and f_hook.backbone is not None
        assert f_wrap.adapter is not None and f_hook.adapter is not None
        assert torch.equal(f_wrap.backbone.base.weight, f_hook.backbone.base.weight)
        assert torch.equal(f_wrap.backbone.out_proj.weight, f_hook.backbone.out_proj.weight)
        assert torch.equal(f_wrap.adapter.fc1.weight, f_hook.adapter.fc1.weight)
        with torch.no_grad():
            assert torch.equal(f_wrap._eval_probe(), f_hook._eval_probe())


def test_exp6_smoke_unconditioned_pure_adversarial_and_ratio_telemetry() -> None:
    """Exp 6 smoke enforces t1c_ot_active==False and logs both spectral & functional displacement ratios."""
    res = run_exp6(device="cpu", seed=PROTOCOL_SEED, smoke=True, recipe_name="unified_v21")
    assert res["verdict"]["status"] == "SMOKE_OK"
    assert res["preflight"]["passed"] is True
    assert res["scorer_controls"]["all_matched"] is True
    assert set(res["verdict"]["sub_verdicts"].keys()) == {"6A_tall_orth", "6B_bottleneck_orth"}

    arms = res["arms"]
    for arm_id, arm_doc in arms.items():
        if arm_id not in ("6D_diag_unif_01x", "6D_diag_decoup_16x"):
            _assert_stock_unified_v20(arm_doc["recipe"])
        else:
            assert arm_doc["is_diagnostic_cohort"] is True
        t = arm_doc["telemetry"]
        assert t["has_cont_cond"] is False, arm_id
        assert t["t1c_ot_active"] is False, arm_id
        assert arm_doc["final_metrics"]["t1c_ot_active_flag"] == 0.0, arm_id
        assert math.isfinite(t["step1_spectral_ratio_g_over_d_ar2"]), arm_id
        assert math.isfinite(t["median_func_disp_ratio_g_over_d"]), arm_id

    # Tall LoRA 1-step spectral ratio is > 10x while realized functional ratio is far smaller.
    t_6a = arms["6A_tall_lora_orth"]["telemetry"]
    assert t_6a["step1_spectral_ratio_g_over_d_ar2"] > 10.0
    # Wide down-projection bottleneck (16, 2048) drives stronger functional displacement than 6A.
    t_6b = arms["6B_bottleneck_lora_orth"]["telemetry"]
    assert t_6b["median_func_disp_ratio_g_over_d"] > t_6a["median_func_disp_ratio_g_over_d"]


def test_exp7_smoke_combined_slider_shape_and_telemetry() -> None:
    """Exp 7 smoke exercises all 6 combined slider properties & wide Conv2d spatial_cap==1.0 on unified_v21."""
    res = run_exp7(device="cpu", seed=PROTOCOL_SEED, smoke=True, recipe_name="unified_v21")
    assert res["verdict"]["status"] == "SMOKE_OK"
    assert res["scorer_controls"]["all_matched"] is True

    arms = res["arms"]
    for arm_id, arm_doc in arms.items():
        _assert_stock_unified_v20(arm_doc["recipe"])
        t = arm_doc["telemetry"]
        assert math.isclose(t["spatial_cap"], 1.0, abs_tol=1e-6), arm_id
        assert t["has_cont_cond"] is True, arm_id
        assert arm_doc["final_metrics"]["finite_fraction"] == 1.0, arm_id

    t_comb = arms["7_combined_zero_init"]["telemetry"]
    assert t_comb["strata_count"] >= 1
    assert t_comb["p_mem"] == 0.0
    assert t_comb["probes_consumed_total"] > 0
    assert t_comb["hook_injected"] is True


def test_deterministic_repeatability_and_cli_receipts(tmp_path: Path) -> None:
    """Running Exp 4–7 via unified CLI is deterministic at seed=0 and writes valid receipts."""
    out_dir = tmp_path / "cli_smoke"
    rc = run_cli_main(
        [
            "--experiments",
            "4,5,6,7",
            "--arms",
            "4A_ctrl_8_16,5_ctrl_uncond,6A_tall_lora_orth,7_combined_zero_init",
            "--recipe",
            "unified_v21",
            "--smoke",
            "--device",
            "cpu",
            "--seed",
            "0",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    for name in ("exp4.json", "exp5.json", "exp6.json", "exp7.json", "summary.json", "leaderboard.md"):
        assert (out_dir / name).is_file(), f"missing {name}"

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["recipe"] == "unified_v21"
    assert set(summary["results"].keys()) == {"exp4", "exp5", "exp6", "exp7"}

    # Exact repeatability check on Exp 5 wrapped vs hook
    r1 = run_exp5(device="cpu", seed=0, smoke=True, arms=["5B_wrapped"], recipe_name="unified_v21")
    r2 = run_exp5(device="cpu", seed=0, smoke=True, arms=["5B_wrapped"], recipe_name="unified_v21")
    assert r1["arms"]["5B_wrapped"]["final_metrics"] == r2["arms"]["5B_wrapped"]["final_metrics"]


def test_checkpoint_continuation_wave_b_fixtures() -> None:
    """Verify exact state-dict continuation in fresh objects across split steps for Exp 4–7."""
    dev = torch.device("cpu")
    with deterministic_scope(PROTOCOL_SEED, dev):
        checks = {
            "exp4a": verify_checkpoint_continuation(
                lambda: Exp4AFixture("4A_ctrl_8_16", device=dev, seed=0, total_steps=8, n_eval_c=8, recipe_name="unified_v21"),
                split_step=4,
                total_steps=8,
            ),
            "exp4b": verify_checkpoint_continuation(
                lambda: Exp4BFixture("4B_b2_randz_const", device=dev, seed=0, total_steps=8, n_eval_c=8, recipe_name="unified_v21"),
                split_step=4,
                total_steps=8,
            ),
            "exp5_trainer": verify_checkpoint_continuation(
                lambda: Exp5ArmFixture("5_ctrl_uncond", device=dev, seed=0, total_steps=8, recipe_name="unified_v21"),
                split_step=4,
                total_steps=8,
            ),
            "exp5_wrapped": verify_checkpoint_continuation(
                lambda: Exp5ArmFixture("5B_wrapped", device=dev, seed=0, total_steps=8, recipe_name="unified_v21"),
                split_step=4,
                total_steps=8,
            ),
            "exp5_hook": verify_checkpoint_continuation(
                lambda: Exp5ArmFixture("5B_hook", device=dev, seed=0, total_steps=8, recipe_name="unified_v21"),
                split_step=4,
                total_steps=8,
            ),
            "exp5_thermal_ctrl": verify_checkpoint_continuation(
                lambda: Exp5ArmFixture("5A_thermal_ctrl", device=dev, seed=0, total_steps=8, recipe_name="unified_v21"),
                split_step=4,
                total_steps=8,
            ),
            "exp6": verify_checkpoint_continuation(
                lambda: Exp6ArmFixture("6A_tall_lora_orth", device=dev, seed=0, total_steps=8, recipe_name="unified_v21"),
                split_step=4,
                total_steps=8,
            ),
            "exp7": verify_checkpoint_continuation(
                lambda: Exp7ArmFixture("7_combined_zero_init", device=dev, seed=0, total_steps=8, n_test=8, recipe_name="unified_v21"),
                split_step=4,
                total_steps=8,
            ),
        }
    for name, res in checks.items():
        assert res["passed"] is True, f"checkpoint continuation mismatch on {name}: {res}"
