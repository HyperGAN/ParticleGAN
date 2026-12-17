"""CPU-only smoke, scorer-control, mechanism-telemetry, and checkpoint tests for Wave A (Exp 1, 2, 3)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from benchmarks.toy_audit.api_bn_dcgan_rgb32 import sample_continuous_rgb32
from experiments.slider_laws import (
    exp1_lockdown,
    exp2_ada,
    exp3_etc,
    run as slider_run,
)
from experiments.slider_laws.common import verify_checkpoint_continuation


def test_wave_a_scorer_controls() -> None:
    for mod_name, fn in (
        ("exp1", exp1_lockdown.exp1_scorer_controls),
        ("exp2", exp2_ada.exp2_scorer_controls),
        ("exp3", exp3_etc.exp3_scorer_controls),
    ):
        res = fn(seed=0)
        assert res["all_matched"], f"{mod_name} scorer controls failed: {res}"
        assert len(res["controls"]) >= 4
        if mod_name == "exp1":
            assert "destructive_high_z_variance_fail" in res["controls"]
        if mod_name == "exp3":
            assert "oracle_rgb48_pass" in res["controls"]
            assert "destructive_rgb48_copy_fail" in res["controls"]


def test_exp2_conditional_marginal_parity() -> None:
    """sample_cond_continuous_rgb32 must match sample_continuous_rgb32 pixel-for-pixel on marginal x."""
    g1 = torch.Generator(device="cpu").manual_seed(12345)
    g2 = torch.Generator(device="cpu").manual_seed(12345)
    x_uncond = sample_continuous_rgb32(32, g1, device="cpu")
    x_cond, c_cond = exp2_ada.sample_cond_continuous_rgb32(32, g2, device="cpu")
    assert torch.equal(x_uncond, x_cond)
    assert c_cond.shape == (32, exp2_ada.C_DIM)
    assert torch.isfinite(c_cond).all()


def test_exp1_smoke_and_bank_regime() -> None:
    res = exp1_lockdown.run_experiment(device="cpu", seed=0, smoke=True, recipe_name="unified_v21")
    assert res["experiment_id"] == "exp1_lockdown"
    assert res["recipe_name"] == "unified_v21"
    assert res["verdict"]["status"] == "SMOKE_OK"
    assert set(res["arms"].keys()) == set(exp1_lockdown.ARM_SPECS.keys())
    for arm_id, arm in res["arms"].items():
        assert arm["final_metrics"]["finite_fraction"] == 1.0, f"{arm_id} non-finite"
        assert arm["telemetry"]["observed_steps"] >= 1
        assert "mean_pred_rel_err" in arm["telemetry"]
        assert "z_spread_rms" in arm["telemetry"]
    # Phase-3 fixed invariants on unified_v21: both 1B (64D Dual Bank) and 1D (16D Primal Bank) populate strata >= 1
    assert res["arms"]["1B_direct_highd"]["telemetry"]["strata_count"] >= 1
    assert res["arms"]["1D_direct_lowd_same_snr"]["telemetry"]["strata_count"] >= 1
    # Verify stock unified_v20 remains cleanly testable for A/B comparison (reproducing high-D blind spot)
    res_v20 = exp1_lockdown.run_experiment(
        device="cpu", seed=0, smoke=True, recipe_name="unified_v20", arms=["1B_direct_highd"]
    )
    assert res_v20["recipe_name"] == "unified_v20"
    assert res_v20["arms"]["1B_direct_highd"]["telemetry"]["strata_count"] == 0


def test_exp1_checkpoint_continuation() -> None:
    def _factory() -> exp1_lockdown.Exp1ArmFixture:
        return exp1_lockdown.Exp1ArmFixture(
            "1B_direct_highd",
            device=torch.device("cpu"),
            seed=0,
            total_steps=8,
            recipe_name="unified_v21",
        )

    out = verify_checkpoint_continuation(_factory, split_step=4, total_steps=8, atol=1e-5)
    assert out["passed"], f"Exp 1 checkpoint continuation mismatch: {out}"


def test_exp2_smoke_and_ada_bypass_telemetry() -> None:
    arms = ["2U_uncond_ctrl", "2B_cond_finite_smallD", "2C_cond_finite_largeD"]
    res = exp2_ada.run_experiment(device="cpu", seed=0, smoke=True, arms=arms, recipe_name="unified_v21")
    assert res["experiment_id"] == "exp2_ada"
    assert res["verdict"]["status"] == "SMOKE_OK"
    assert set(res["arms"].keys()) == set(arms)

    u = res["arms"]["2U_uncond_ctrl"]
    assert u["final_metrics"]["finite_fraction"] == 1.0
    assert u["telemetry"]["has_cont_cond"] is False
    assert u["telemetry"]["spatial_cap"] == 1.0
    assert u["telemetry"]["t1c_ot_active"] is False

    b = res["arms"]["2B_cond_finite_smallD"]
    assert b["final_metrics"]["finite_fraction"] == 1.0
    assert b["telemetry"]["has_cont_cond"] is True
    assert b["telemetry"]["spatial_cap"] == 0.0
    assert b["telemetry"]["margin_initialized"] is True

    c = res["arms"]["2C_cond_finite_largeD"]
    assert c["final_metrics"]["finite_fraction"] == 1.0
    assert c["telemetry"]["has_cont_cond"] is True
    assert c["telemetry"]["spatial_cap"] == 1.0
    assert c["telemetry"]["margin_initialized"] is True


def test_exp3_smoke_etc_and_obs_metric_b2_flip() -> None:
    arms = ["3A_ctrl_b64", "3A_b4", "3A_b2", "3A_rgb48_b2", "3B_nocap_b4"]
    res = exp3_etc.run_experiment(device="cpu", seed=0, smoke=True, arms=arms, recipe_name="unified_v21")
    assert res["experiment_id"] == "exp3_etc"
    assert res["verdict"]["status"] == "SMOKE_OK"
    assert set(res["arms"].keys()) == set(arms)

    for arm_id, arm in res["arms"].items():
        assert arm["final_metrics"]["finite_fraction"] == 1.0, f"{arm_id} non-finite"
        assert arm["telemetry"]["has_cont_cond"] is False

    assert res["arms"]["3A_ctrl_b64"]["telemetry"]["spatial_cap"] == 1.0
    assert res["arms"]["3A_ctrl_b64"]["telemetry"]["t1c_ot_active"] is False

    # B=4 (< 6) keeps t1c OT off on 32x32 (and ETC ring activates once ring_len >= 6)
    assert res["arms"]["3A_b4"]["telemetry"]["t1c_ot_active"] is False

    # Phase-3 fixed invariant: B=2 (< 4) keeps t1c OT off on 32x32 (obs_metric.py:1066 fixed!)
    assert res["arms"]["3A_b2"]["telemetry"]["t1c_ot_active"] is False

    # 48x48 (dim=6912 > 4096) at B=2 cleanly keeps t1c OT off
    assert res["arms"]["3A_rgb48_b2"]["telemetry"]["spatial_cap"] == 1.0
    assert res["arms"]["3A_rgb48_b2"]["telemetry"]["t1c_ot_active"] is False

    # 3B NarrowConvMLPCritic32 has spatial_cap == 0.0
    assert res["arms"]["3B_nocap_b4"]["telemetry"]["spatial_cap"] == 0.0
    assert res["arms"]["3B_nocap_b4"]["telemetry"]["t1c_ot_active"] is False


def test_cli_runner_smoke(tmp_path: Path) -> None:
    rc = slider_run.main(
        [
            "--experiments",
            "1",
            "--arms",
            "1A_residual,1B_direct_highd",
            "--recipe",
            "unified_v21",
            "--smoke",
            "--device",
            "cpu",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    exp1_json = tmp_path / "exp1.json"
    summary_json = tmp_path / "summary.json"
    leaderboard_md = tmp_path / "leaderboard.md"
    assert exp1_json.is_file()
    assert summary_json.is_file()
    assert leaderboard_md.is_file()

    payload = json.loads(exp1_json.read_text(encoding="utf-8"))
    assert payload["experiment_id"] == "exp1_lockdown"
    assert set(payload["arms"].keys()) == {"1A_residual", "1B_direct_highd"}

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["experiments"] == ["1"]
    assert "exp1" in summary["results"]
    assert "Exp 1" in leaderboard_md.read_text(encoding="utf-8")
