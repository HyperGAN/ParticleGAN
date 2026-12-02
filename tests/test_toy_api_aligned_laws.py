"""Comprehensive public-API, semantic-control, RNG/continuation, and fail-closed tests for Aligned Laws v3 probes."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest
import torch

from benchmarks.toy_audit import api_aligned_laws_123 as al123
from benchmarks.toy_audit import api_aligned_laws_45 as al45
from benchmarks.toy_audit import api_contract
from experiments.forge import adapters, aligned_laws_adapter, views
from experiments.forge.planning import load_idea
from experiments.forge.state import state_digest
from particlegan.training import _has_bf16_convolution

ROOT = Path(__file__).resolve().parents[1]

ALL_17_PROBES = al123.TASKS + al45.TASKS

NEW_V4_PROBES = (
    "fl_law2_deriv_smooth_vit",
    "fl_law3_cond_fiber_tail",
    "fl_law3_bigan_continuous_inv",
    "fl_law4_narrow_trust_kreiss",
    "fl_law4_bn_conv_stability",
)

FORBIDDEN_THRESHOLD_FRAGMENTS = (
    "stiff_gate",
    "s_th",
    "d_max_s1",
    "mean_dz",
    "peak_rms",
    "r_stable",
    "band_scale",
    "step_ms",
    "diag_",
)


def test_aligned_laws_exports_problem_only_thresholds_and_axiom_v7_allowlist() -> None:
    assert len(al123.TASKS) == 10
    assert len(al45.TASKS) == 7
    assert len(ALL_17_PROBES) == 17
    assert set(ALL_17_PROBES) == aligned_laws_adapter.ALIGNED_LAWS_KINDS

    # Pre-wired seams: both probe modules include "axiom", "axiom_v7", and "wfr_core"
    for mod in (al123, al45):
        assert {"axiom", "axiom_v7", "wfr_core"} <= mod._NO_EMA_FORMULATIONS

    for mod in (al123, al45):
        assert mod.HOST_DEFINITIONS is mod.SPECS
        assert set(mod.SPECS) == set(mod.TASKS)
        assert set(mod.THRESHOLDS) == set(mod.TASKS)
        for tid in mod.TASKS:
            spec = mod.SPECS[tid]
            assert spec["task_id"] == spec["case_id"] == spec["kind"] == tid
            assert "learnable" not in spec["prior"]
            assert int(spec["observations"]) == 24
            assert int(spec["minimum_stable_checks"]) == 5
            json.dumps(spec, allow_nan=False)

            rows = mod.THRESHOLDS[tid]
            assert rows[0] == ["finite_fraction", "==", 1.0]
            for metric_name, op, bound in rows:
                assert isinstance(metric_name, str) and metric_name
                lower = metric_name.lower()
                for frag in FORBIDDEN_THRESHOLD_FRAGMENTS:
                    assert frag not in lower, f"{tid}: forbidden threshold metric {metric_name!r}"
                assert op in {"<=", ">=", "=="}
                assert isinstance(bound, (int, float)) and not isinstance(bound, bool) and math.isfinite(float(bound))


def test_all_oracle_pass_and_destructive_negative_controls_without_rng_leak() -> None:
    rng_before = torch.get_rng_state().clone()
    c123 = al123.oracle_controls()
    c45 = al45.oracle_controls()
    assert torch.equal(rng_before, torch.get_rng_state())

    assert len(c123) >= 20
    assert len(c45) >= 14
    all_controls = {**c123, **c45}
    for name, ctrl in all_controls.items():
        assert ctrl["passed"] is ctrl["expected_pass"], f"Control mismatch on {name}: {ctrl}"
        assert math.isfinite(ctrl["min_margin"]), f"Non-finite margin on {name}: {ctrl}"
        if ctrl["expected_pass"]:
            assert ctrl["min_margin"] >= 0.0 and ctrl["failed_bounds"] == []
        else:
            assert ctrl["min_margin"] < 0.0 and len(ctrl["failed_bounds"]) >= 1

    # Explicitly assert the 4 mandatory destructive controls named in Stage 2 spec (#16 §4)
    assert all_controls["fl_law4_swap_dead_critic_fail"]["expected_pass"] is False
    assert all_controls["fl_law4_swap_dead_critic_fail"]["passed"] is False
    assert all_controls["fl_law3_obs_half_shrink_fail"]["expected_pass"] is False
    assert all_controls["fl_law3_obs_half_shrink_fail"]["passed"] is False
    assert all_controls["fl_law3_fiber_bigan_snap_fail"]["expected_pass"] is False
    assert all_controls["fl_law3_fiber_bigan_snap_fail"]["passed"] is False
    assert all_controls["fl_law5_energy_cheap_zero_yield_fail"]["expected_pass"] is False
    assert all_controls["fl_law5_energy_cheap_zero_yield_fail"]["passed"] is False

    # Fail-closed NaN / Inf checks
    nan_obs = al123.score_fl_law3_obs_indep_mask_v2(torch.full((64, 8), float("nan")))
    assert nan_obs["passed"] is False and nan_obs["metrics"]["finite_fraction"] == 0.0
    inf_obs = al45.score_fl_law5_energy_action_frontier(torch.full((64, 2), float("inf")))
    assert inf_obs["passed"] is False and inf_obs["metrics"]["finite_fraction"] == 0.0


def _make_fixture(tid: str, *, device: str = "cpu", seed: int = 0, recipe_name: str = "axiom", max_steps: int = 4):
    if tid in al123.TASKS:
        return al123.build_case(tid, device=device, seed=seed, recipe_name=recipe_name, max_steps=max_steps)
    return al45.build_case(tid, device=device, seed=seed, recipe_name=recipe_name, max_steps=max_steps)


def test_masked_obs_zero_invariant_and_resbn_fp32_isomorphism() -> None:
    # Law 3.1: ObservationMaskGenerator must produce strictly zero-masked (x*m, m) matching #17 Case B during training
    fx_mask = _make_fixture("fl_law3_obs_indep_mask_v2", device="cpu", seed=0, recipe_name="axiom", max_steps=4)
    fx_mask.step()  # binds a training-time 4-of-8 mask onto G
    z, _ = fx_mask.trainer.prior.sample(32, generator=torch.Generator().manual_seed(1))
    m_train = al123.sample_obs8_masks(32, torch.Generator().manual_seed(2))
    fx_mask.trainer.G.set_active_mask(m_train)
    masked_out = fx_mask.trainer.G(z)
    assert masked_out.shape == (32, 16)
    x_obs, mask = masked_out[:, :8], masked_out[:, 8:]
    assert bool(((mask == 0.0) | (mask == 1.0)).all().item())
    assert 0.0 < float(mask.mean().item()) < 1.0
    assert float(((1.0 - mask) * x_obs).abs().amax().item()) <= 1e-6

    # Law 4.2 (P1.7): width=32 ResBN twins must have _has_bf16_convolution == False on BOTH Linear and Conv1x1
    fx_res = _make_fixture("fl_law4_cond_resbn_conv1x1_v3", device="cpu", seed=0, recipe_name="axiom", max_steps=4)
    assert _has_bf16_convolution(fx_res.trainer.G) is False
    assert _has_bf16_convolution(fx_res.trainer.D) is False
    assert _has_bf16_convolution(fx_res.aux_trainers["conv1x1"].G) is False
    assert _has_bf16_convolution(fx_res.aux_trainers["conv1x1"].D) is False


def test_fresh_process_import_order_independence() -> None:
    code_a = (
        "import particlegan; "
        "from benchmarks.toy_audit import api_aligned_laws_123, api_aligned_laws_45; "
        "assert len(api_aligned_laws_123.TASKS) == 10 and len(api_aligned_laws_45.TASKS) == 7"
    )
    code_b = (
        "from benchmarks.toy_audit import api_aligned_laws_123, api_aligned_laws_45; "
        "import particlegan; "
        "assert len(api_aligned_laws_123.TASKS) == 10 and len(api_aligned_laws_45.TASKS) == 7"
    )
    for snippet in (code_a, code_b):
        proc = subprocess.run([sys.executable, "-c", snippet], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, proc.stderr[-1500:]


def test_api_run_list_discovers_all_twelve_aligned_laws_probes() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "benchmarks.toy_audit.api_run", "--list"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr[-1500:]
    for tid in ALL_17_PROBES:
        assert tid in proc.stdout, f"api_run --list missing {tid}"
    discovered = api_contract.discover()
    assert set(ALL_17_PROBES) <= set(discovered)


@pytest.mark.parametrize(
    "tid,recipe_name",
    [
        ("fl_law3_obs_indep_mask_v2", "axiom"),
        ("fl_law1_chart_smooth_and_atomic", "unified_v15"),
        ("fl_law2_deriv_smooth_vit", "axiom"),
        ("fl_law3_fiber_cond_and_bigan", "minimal"),
        ("fl_law3_cond_fiber_tail", "minimal"),
        ("fl_law3_bigan_continuous_inv", "minimal"),
        ("fl_law4_cond_swap_deep_critic_v2", "axiom"),
        ("fl_law4_cond_resbn_conv1x1_v3", "axiom"),
        ("fl_law4_narrow_trust_kreiss", "axiom"),
        ("fl_law4_bn_conv_stability", "axiom"),
        ("fl_law4_cond_scale_shock_and_nvfp4", "axiom"),
        ("fl_law5_energy_action_frontier", "unified_v15"),
    ],
)
def test_exact_checkpoint_continuation_and_observe_purity(tid: str, recipe_name: str) -> None:
    fx_full = _make_fixture(tid, device="cpu", seed=0, recipe_name=recipe_name, max_steps=4)
    for _ in range(2):
        fx_full.step()
    snap = deepcopy(fx_full.state_dict())

    # Observe must not mutate global RNG or fixture state
    g_before = torch.get_rng_state().clone()
    obs_a = fx_full.observe(n=64, seed=10000)
    obs_b = fx_full.observe(n=64, seed=10000)
    assert torch.equal(g_before, torch.get_rng_state())
    assert obs_a["metrics"] == obs_b["metrics"]

    for _ in range(2):
        fx_full.step()
    out_full = fx_full.observe(n=64, seed=10000)

    # Restore into a fresh fixture initialized with a different seed (99) and advance 2 steps
    fx_res = _make_fixture(tid, device="cpu", seed=99, recipe_name=recipe_name, max_steps=4)
    fx_res.load_state_dict(snap)
    for _ in range(2):
        fx_res.step()
    out_res = fx_res.observe(n=64, seed=10000)

    assert state_digest(fx_full.state_dict()) == state_digest(fx_res.state_dict())
    assert fx_full.batch_sequence_sha256 == fx_res.batch_sequence_sha256
    assert out_full["metrics"] == out_res["metrics"]


def test_adapter_prefix_gif_aux_audits_and_fail_closed_grading(tmp_path: Path) -> None:
    tasks = views.load_tasks(ROOT)
    axiom = load_idea(ROOT, "axiom-v6")
    r1r2 = load_idea(ROOT, "t4-ctrl-r1r2-adam")

    # Test paired twins with aux_trainers AND all 5 new standalone v4 probes (goal.gif + guards + fail-closed grading)
    for tid, cand, expect_aux in (
        ("fl_law5_energy_action_frontier", axiom, True),
        ("fl_law4_cond_resbn_conv1x1_v3", axiom, True),
        ("fl_law3_fiber_cond_and_bigan", r1r2, True),
        ("fl_law2_deriv_smooth_vit", axiom, False),
        ("fl_law3_cond_fiber_tail", r1r2, False),
        ("fl_law3_bigan_continuous_inv", r1r2, False),
        ("fl_law4_narrow_trust_kreiss", axiom, False),
        ("fl_law4_bn_conv_stability", axiom, False),
    ):
        frozen_task = tasks[tid]
        prefix_task = deepcopy(frozen_task)
        pt_id = f"{tid}-software-prefix"
        prefix_task["id"] = pt_id
        prefix_task["execution"]["steps"] = 4
        prefix_task["execution"]["host_definition"]["steps"] = 4
        prefix_task["evaluation"]["observations"] = 2
        prefix_task["evaluation"]["eval_samples"] = 64

        out_dir = tmp_path / tid
        req = {"candidate": cand, "protocol": {"seed": 0}, "tasks": {pt_id: prefix_task}}
        receipt = adapters.run_task(req, {"task_id": pt_id}, out_dir, "cpu")
        ev = receipt["evidence"]

        # Actual-training GIF exists and has expected frames
        gif_path = out_dir / "goal.gif"
        assert gif_path.is_file()
        with Image.open(gif_path) as im:
            assert getattr(im, "n_frames", 1) == 2

        # Guards: primary AND all auxiliary twins audited
        guards = ev["guards"]
        assert guards["all_finite"] is True
        assert guards["hooks_exercised"] is True
        assert guards["unintended_rng_deviations"] == 0
        if expect_aux:
            assert guards.get("aux_trainers"), f"{tid}: paired twin aux_trainers audit missing"
            for aux_name, aux_info in guards["aux_trainers"].items():
                assert aux_info["hooks_exercised"] is True, f"{tid}:{aux_name} hooks failed"
                assert aux_info["completed_steps"] == 4

        # Fail-closed grading: mutated prefix task -> INVALID; prefix evidence against full frozen task -> INCOMPLETE
        assert views.grade_result(prefix_task, receipt)["status"] == "INVALID"
        assert views.grade_result(frozen_task, receipt)["status"] == "INCOMPLETE"

    # Synthetic full-budget grading checks (PASS with peak_critic_valley_auc despite terminal decay, FAIL dead critic)
    task = tasks["fl_law4_cond_swap_deep_critic_v2"]
    steps = int(task["execution"]["steps"])
    count = int(task["evaluation"]["observations"])
    expected_steps = sorted({math.ceil(i * steps / count) for i in range(1, count + 1)})
    passing_metrics = {
        "finite_fraction": 1.0,
        "modes": 8,
        "hq": 0.95,
        "mass_tv": 0.05,
        "valley_fraction": 0.01,
        "critic_valley_auc": 0.72,
        "peak_critic_valley_auc": 0.94,
    }
    failing_metrics = {**passing_metrics, "critic_valley_auc": 0.50, "peak_critic_valley_auc": 0.50}

    from dataclasses import asdict
    from experiments.forge.mechanisms import NAMES as MECHANISM_NAMES
    from experiments.forge.priors import prior_policy_receipt
    from particlegan import MoGParticlePrior, get_recipe

    recipe_obj = get_recipe("axiom")
    pp_receipt = prior_policy_receipt(recipe_obj, MoGParticlePrior(256, 4, sigma=0.08))
    mech_audit = {
        "mechanisms": {
            name: {"requested": False, "enabled": False, "calls": 0, "eligible": 0, "applied": 0}
            for name in MECHANISM_NAMES
        }
    }

    def _make_receipt(obs_metrics: list[dict]) -> dict:
        pts = [{"step": s, **m} for s, m in zip(expected_steps, obs_metrics)]
        return {
            "recipe": asdict(recipe_obj),
            "evidence": {
                "aligned_laws_contract": aligned_laws_adapter._contract_payload(
                    "fl_law4_cond_swap_deep_critic_v2", al45.SPECS["fl_law4_cond_swap_deep_critic_v2"]
                ),
                "actual_training_gif": {"path": "goal.gif", "sha256": "a" * 64, "frames": len(pts)},
                "observations": pts,
                "live": pts[-1],
                "scoring_weights": "live",
                "sampling_contract_version": 1,
                "sampling_law": "public_prior_without_output_noise",
                "eval_output_noise": "clean",
                "prior_policy": pp_receipt,
                "guards": {
                    "all_finite": True,
                    "optimizer_updates": {"generator": steps, "discriminator": steps, "prior": steps},
                    "hooks_exercised": True,
                    "mechanism_audit": mech_audit,
                    "unintended_rng_deviations": 0,
                },
            }
        }

    # All 24 passing -> PASS with positive continuous suffix_min_margin (excluding equality guards!)
    pass_rec = _make_receipt([passing_metrics] * len(expected_steps))
    v_pass = views.grade_result(task, pass_rec)
    assert v_pass["status"] == "PASS"
    assert v_pass["metrics"]["suffix_min_margin"] > 0.0

    # Dead critic (AUC=0.50) in terminal suffix -> FAIL with negative suffix_min_margin
    fail_rec = _make_receipt([failing_metrics] * len(expected_steps))
    v_fail = views.grade_result(task, fail_rec)
    assert v_fail["status"] == "FAIL"
    assert v_fail["metrics"]["suffix_min_margin"] < 0.0

    # Tampered contract -> INVALID
    bad_contract = deepcopy(pass_rec)
    bad_contract["evidence"]["aligned_laws_contract"]["num_particles"] = 999
    assert views.grade_result(task, bad_contract)["status"] == "INVALID"

    # Missing GIF -> INCOMPLETE
    no_gif = deepcopy(pass_rec)
    del no_gif["evidence"]["actual_training_gif"]
    assert views.grade_result(task, no_gif)["status"] == "INCOMPLETE"


def test_fiber_tail_exact_oracle_passes_24_of_24_eval_seeds() -> None:
    """Regression: analytical memoryless chi2_2 outer-5% tail evaluation passes exact oracle on 24/24 seeds."""
    passed = 0
    for s in range(24):
        g = torch.Generator().manual_seed(2000 + s)
        y, c, strata = al123.sample_fiber_tail_batch(512, g)
        res = al123.score_fl_law3_cond_fiber_tail(y, cond_contexts=c, cond_strata=strata)
        if res["passed"]:
            passed += 1
    assert passed == 24, f"Exact oracle only passed {passed}/24 eval seeds on fl_law3_cond_fiber_tail"


def test_swap_deep_critic_peak_auc_resolves_nash_paradox_and_catches_constant_critic() -> None:
    """Regression: peak_critic_valley_auc >= 0.85 passes Nash terminal decay and catches oracle-G + constant-D."""
    g = torch.Generator().manual_seed(42)
    ora = al45.sample_ring8_target(2048, g)

    # Healthy 3L trajectory peaks >=0.95 then decays to 0.72 at Nash equilibrium -> PASS
    healthy = al45.score_fl_law4_cond_swap_deep_critic_v2(
        ora, critic_valley_auc=0.72, peak_critic_valley_auc=0.95
    )
    assert healthy["passed"] is True
    assert healthy["metrics"]["peak_critic_valley_auc"] == pytest.approx(0.95)
    assert healthy["metrics"]["critic_valley_auc"] == pytest.approx(0.72)

    # Oracle G + dead/constant D -> peak_critic_valley_auc == 0.50 -> FAIL
    dead = al45.score_fl_law4_cond_swap_deep_critic_v2(
        ora, critic_valley_auc=0.50, peak_critic_valley_auc=0.50
    )
    assert dead["passed"] is False
    assert any("peak_critic_valley_auc" in b for b in dead["failed_bounds"])


def test_smooth_vit_penalty_grad_cos_ror_across_recipes_without_swallowed_typeerror() -> None:
    """Regression: _penalty_grad_cos_ror_probe aligns cleanly on UnifiedV15, BCAP/autograd, Axiom, and AxiomV7."""
    g = torch.Generator().manual_seed(123)
    xr = al123.sample_sprites_target(16, g)
    xf = al123.sample_sprites_target(16, g) + 0.1 * torch.randn(16, 3, 32, 32, generator=g)
    for recipe_name in ("bcap", "unified_v15", "axiom", "axiom_v7"):
        fx = al123.build_case("fl_law2_deriv_smooth_vit", device="cpu", seed=0, recipe_name=recipe_name, max_steps=4)
        if recipe_name != "bcap":
            fx.step()
        pen = getattr(fx.trainer, "penalty", getattr(fx.trainer, "_critic_penalty", None))
        cos = al123._penalty_grad_cos_ror_probe(fx.trainer.D, pen, xr, xf, num_probes=32, seed=7)
        assert math.isfinite(cos) and cos >= 0.90, f"{recipe_name} smooth_vit cos_ror={cos:.4f} < 0.90"


def test_scale_shock_restores_scale_matched_output_generator() -> None:
    """Regression: fl_law4_cond_scale_shock_and_nvfp4 restores ScaledOutputGenerator at 1e-4 and 1e+3."""
    from benchmarks.toy_audit.api_four_laws_4 import ScaledOutputGenerator

    fx = al45.build_case("fl_law4_cond_scale_shock_and_nvfp4", device="cpu", seed=0, recipe_name="axiom", max_steps=4)
    assert isinstance(fx.trainer.G, ScaledOutputGenerator)
    assert isinstance(fx.aux_trainers["high_scale"].G, ScaledOutputGenerator)
    assert fx.trainer.G.output_scale == pytest.approx(al45._SCALE_LOW)
    assert fx.aux_trainers["high_scale"].G.output_scale == pytest.approx(al45._SCALE_HIGH)
    with torch.no_grad():
        lo_rms = float(fx.trainer.sample(64, output_noise=False).pow(2).mean().sqrt().item())
        hi_rms = float(fx.aux_trainers["high_scale"].sample(64, output_noise=False).pow(2).mean().sqrt().item())
    assert lo_rms < 1e-3, f"low_scale init RMS too large (cold-shrinkage trap): {lo_rms}"
    assert hi_rms > 1e1, f"high_scale init RMS too small: {hi_rms}"


def test_codim1_circle_counterexample_normal_bundle_telemetry() -> None:
    """PR #694 Law 2 circle counterexample: full-rank Sigma_Y with vanishing logits yet |2aR| normal force."""
    radius = al123._CODIM1_RADIUS
    g = torch.Generator().manual_seed(694)
    pts = al123.sample_codim1_target(512, g)

    # Global covariance on S^1_R is (R^2 / 2) I_2 -> strictly full rank (trivial ker(Sigma_Y) = {0})
    centered = pts - pts.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / float(len(pts))
    eigvals = torch.linalg.eigvalsh(cov)
    assert float(eigvals.min().item()) > 0.8 * (0.5 * radius * radius)

    class _CircleRadialCritic(torch.nn.Module):
        def __init__(self, coeff: float) -> None:
            super().__init__()
            self.coeff = float(coeff)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.coeff * (x.pow(2).sum(dim=1) - (radius * radius))

    a = 1.25
    radial_critic = _CircleRadialCritic(a)
    with torch.no_grad():
        assert float(radial_critic(pts).abs().max().item()) <= 1e-6

    obs = al123._public_circle_normal_critic_observables(radial_critic, pts)
    expected = 2.0 * abs(a) * radius
    assert obs["critic_normal_grad_med"] == pytest.approx(expected, rel=1e-5)
    assert obs["critic_normal_grad_p99"] == pytest.approx(expected, rel=1e-5)

    zero_obs = al123._public_circle_normal_critic_observables(_CircleRadialCritic(0.0), pts)
    assert zero_obs["critic_normal_grad_med"] == pytest.approx(0.0, abs=1e-7)
    assert zero_obs["critic_normal_grad_p99"] == pytest.approx(0.0, abs=1e-7)

    # Live fixture emits finite non-negative normal-bundle telemetry without mutating RNG or D.training
    fx = al123.build_case("fl_law2_dissip_codim1_v2", device="cpu", seed=0, recipe_name="axiom", max_steps=4)
    fx.step()
    was_train = fx.trainer.D.training
    rng_before = torch.get_rng_state().clone()
    live_obs = fx.observe(n=64, seed=10000)
    assert torch.equal(rng_before, torch.get_rng_state())
    assert fx.trainer.D.training is was_train
    for key in ("critic_normal_grad_med", "critic_normal_grad_p99"):
        val = live_obs["metrics"][key]
        assert math.isfinite(val) and 0.0 <= val < 999.0
