"""Tests for Global-Minima GAN stretch experiments (exact 4-ReLU algebraic & HiGHS LP polytope)."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

import pytest
import torch

from benchmarks.toy_audit import api_conditionals, api_global_minima
from experiments.forge import adapters, global_minima_adapter
from experiments.forge.contracts import file_hash
from experiments.forge.planning import load_idea
from experiments.forge.views import grade_result, load_view, view_fingerprint
from particlegan import init as pg_init

ROOT = Path(__file__).resolve().parents[1]


def _load_task(task_id: str) -> dict:
    return json.loads((ROOT / "configs/forge/tasks" / f"{task_id}.json").read_text(encoding="utf-8"))


def _load_candidate(cid: str = "unified-v17") -> dict:
    return load_idea(ROOT, cid)


def test_algebraic_exact_planted_oracle_and_minimal_capacity():
    gen = api_global_minima.MinimalAlgebraicReLUGenerator(z_dim=2)
    param_count = sum(p.numel() for p in gen.parameters())
    assert param_count == 42

    # Every parameter must be natively declared by particlegan.init (no custom exemptions).
    decls = pg_init.declarations(gen)
    assert decls and all(spec is not None for spec in decls.values())

    api_global_minima.load_exact_algebraic_oracle_(gen)
    u = torch.randn((4096, 2), generator=torch.Generator().manual_seed(1234))
    with torch.no_grad():
        out = gen(u)
        exact = api_global_minima.algebraic_exact_outputs(u)
    assert float((out - exact).abs().max().item()) < 1e-6

    obs = api_global_minima.score_global_minima_algebraic_net(out)
    assert obs["passed"] is True, obs["failed_bounds"]
    assert obs["metrics"]["algebraic_rms_err"] < 1e-6
    assert obs["metrics"]["algebraic_p99_err"] < 1e-6

    # Affine prior gauge invariance: for any invertible z = A u + c, exact global minimum remains in Linear(2, 4).
    A = torch.tensor([[1.3, -0.4], [0.6, 0.9]], dtype=torch.float32)
    shift = torch.tensor([0.5, -0.8], dtype=torch.float32)
    A_inv = torch.linalg.inv(A)
    gen_gauge = api_global_minima.load_exact_algebraic_oracle_(api_global_minima.MinimalAlgebraicReLUGenerator())
    with torch.no_grad():
        w1_orig = gen_gauge.net[0].weight.clone()
        gen_gauge.net[0].weight.copy_(w1_orig @ A_inv)
        gen_gauge.net[0].bias.copy_(-(w1_orig @ A_inv @ shift))
        z_shifted = u @ A.T + shift
        out_gauge = gen_gauge(z_shifted)
    assert float((out_gauge - exact).abs().max().item()) < 1e-5

    # Deleting ANY of the 4 minimal ReLU units forces failure (no redundant neurons!).
    for dead_idx in range(4):
        dead_gen = api_global_minima.load_exact_algebraic_oracle_(api_global_minima.MinimalAlgebraicReLUGenerator())
        with torch.no_grad():
            dead_gen.net[2].weight[:, dead_idx].zero_()
            dead_out = dead_gen(u)
        dead_obs = api_global_minima.score_global_minima_algebraic_net(dead_out)
        assert dead_obs["passed"] is False, f"expected dead ReLU {dead_idx} to fail"


def test_lp_polytope_highs_exact_agreement_and_geometry():
    stats = api_global_minima.verify_lp_polytope_with_highs(num_angles=360)
    assert stats["max_obj_diff"] < 1e-10
    assert stats["max_x_diff"] < 1e-9
    assert stats["vertices_hit"] == 6.0

    probs = api_global_minima._LP_CONE_PROBS_NP
    assert len(probs) == 6
    assert math.isclose(float(probs.sum()), 1.0, rel_tol=0.0, abs_tol=1e-11)
    assert all(float(p) > 0.08 for p in probs)
    # Asymmetric polytope: distinct normal-cone weights.
    assert len({round(float(p), 4) for p in probs}) == 6


def test_all_semantic_oracle_and_destructive_controls():
    controls = api_global_minima.oracle_controls()
    assert len(controls) == 11
    for name, ctrl in controls.items():
        assert ctrl["passed"] is ctrl["expected_pass"], f"control {name} failed: {ctrl}"

    assert "input_cov_err <= 0.25" in controls["alg_zero_collapse_fail"]["failed_bounds"]
    assert "algebraic_rms_err <= 0.06" in controls["alg_linear_ols_no_kink_fail"]["failed_bounds"]
    assert "quadrant_mass_tv <= 0.1" in controls["alg_dead_relu_3cone_fail"]["failed_bounds"]
    assert "finite_fraction == 1.0" in controls["alg_nonfinite_fail"]["failed_bounds"]

    assert "vertices_covered == 6" in controls["lp_single_vertex_collapse_fail"]["failed_bounds"]
    assert "lp_abs_opt_gap_mean <= 0.06" in controls["lp_interior_centroid_ghost_fail"]["failed_bounds"]
    assert "lp_feas_violation_mean <= 0.04" in controls["lp_infeasible_overshoot_fail"]["failed_bounds"]
    assert "lp_vertex_rms_err <= 0.15" in controls["lp_shuffled_pairing_fail"]["failed_bounds"]
    assert "finite_fraction == 1.0" in controls["lp_nonfinite_fail"]["failed_bounds"]


def test_task_validation_preflight_and_fail_closed_grading():
    cand = _load_candidate("unified-v17")
    for task_id in api_global_minima.TASKS:
        task = _load_task(task_id)
        spec = global_minima_adapter.validate_task(task, root=ROOT)
        assert spec["kind"] == task_id
        assert adapters.adapter_preflight(task, cand, root=ROOT) == []

        # Tampered source hash fails closed.
        bad_src = deepcopy(task)
        first_key = next(iter(bad_src["evaluation"]["sources"]))
        bad_src["evaluation"]["sources"][first_key] = "0" * 64
        assert adapters.adapter_preflight(bad_src, cand, root=ROOT)

        # Tampered threshold fails closed.
        bad_thr = deepcopy(task)
        bad_thr["evaluation"]["thresholds"][0][2] = 0.5
        assert adapters.adapter_preflight(bad_thr, cand, root=ROOT)

        # Tampered prior learnable field fails closed.
        bad_prior = deepcopy(task)
        bad_prior["execution"]["prior"]["learnable"] = False
        assert adapters.adapter_preflight(bad_prior, cand, root=ROOT)

        # Fail-closed grading on missing/tampered evidence.
        res_missing_contract = grade_result(task, {"status": "COMPLETED", "evidence": {}})
        assert res_missing_contract["status"] == "INCOMPLETE"

        valid_contract = global_minima_adapter._contract_payload(task_id, spec)
        bad_contract = {**valid_contract, "prior_sigma": 9.99}
        assert global_minima_adapter.grade(task, {})[0] == "INCOMPLETE"
        assert global_minima_adapter.grade(task, {"global_minima_contract": bad_contract})[0] == "INVALID"
        assert global_minima_adapter.grade(task, {"global_minima_contract": valid_contract})[0] == "INCOMPLETE"
        assert (
            global_minima_adapter.grade(
                task,
                {
                    "global_minima_contract": valid_contract,
                    "actual_training_gif": {"sha256": "abc"},
                    "observations": [{"step": 1}],
                    "live": {"step": 1},
                },
            )[0]
            == "INCOMPLETE"
        )


@pytest.mark.parametrize("task_id", api_global_minima.TASKS)
def test_short_software_prefixes_render_gifs_isolate_rng_and_exact_continuation(tmp_path: Path, task_id: str):
    cand = _load_candidate("unified-v17")
    base_task = _load_task(task_id)

    prefix_task = deepcopy(base_task)
    prefix_task["id"] = f"{task_id}-software-prefix"
    prefix_task["execution"]["steps"] = 4
    prefix_task["execution"]["host_definition"]["steps"] = 4
    prefix_task["execution"]["host_definition"]["observations"] = 2
    prefix_task["execution"]["host_definition"]["eval_samples"] = 64
    prefix_task["execution"]["host_definition"]["minimum_stable_checks"] = 2
    prefix_task["evaluation"]["observations"] = 2
    prefix_task["evaluation"]["eval_samples"] = 64
    prefix_task["evaluation"]["minimum_stable_checks"] = 2

    request = {"candidate": cand, "protocol": {"seed": 0}}
    torch.manual_seed(4242)
    rng_before = torch.get_rng_state().clone()
    out_a = tmp_path / f"{task_id}_a"
    out_b = tmp_path / f"{task_id}_b"

    rec_a = global_minima_adapter.run(request, prefix_task, out_a, "cpu")
    rng_after = torch.get_rng_state().clone()
    assert torch.equal(rng_before, rng_after), "adapter run mutated ambient CPU RNG"

    rec_b = global_minima_adapter.run(request, prefix_task, out_b, "cpu")
    ev_a, ev_b = rec_a["evidence"], rec_b["evidence"]
    assert ev_a["initial_parameters"] == ev_b["initial_parameters"]
    assert ev_a["batch_sequence_sha256"] == ev_b["batch_sequence_sha256"]
    assert ev_a["observations"] == ev_b["observations"]
    assert len(ev_a["observations"]) == 2
    assert ev_a["live"]["step"] == 4

    gif_path = Path(ev_a["actual_training_gif"]["path"])
    assert gif_path.is_file()
    assert file_hash(gif_path) == ev_a["actual_training_gif"]["sha256"]
    assert ev_a["actual_training_gif"]["frames"] == 2

    # Exact checkpoint/resume continuation on the public-API fixture across a fresh object.
    case_id = base_task["execution"]["host_definition"]["case_id"]
    f_full = api_global_minima.build_case(case_id, device="cpu", seed=0, recipe_name="unified_v17", max_steps=6)
    for _ in range(6):
        f_full.step()
    obs_full = f_full.observe(n=64, seed=777)

    f_part = api_global_minima.build_case(case_id, device="cpu", seed=0, recipe_name="unified_v17", max_steps=6)
    for _ in range(3):
        f_part.step()
    ckpt = f_part.state_dict()

    f_resumed = api_global_minima.build_case(case_id, device="cpu", seed=0, recipe_name="unified_v17", max_steps=6)
    f_resumed.load_state_dict(ckpt)
    for _ in range(3):
        f_resumed.step()
    obs_resumed = f_resumed.observe(n=64, seed=777)

    assert f_resumed.completed_steps == 6
    assert f_resumed.batch_sequence_sha256 == f_full.batch_sequence_sha256
    assert obs_resumed["metrics"] == obs_full["metrics"]


def test_view_chain_global_minima_stretch_and_dispatch():
    view = load_view(ROOT, "discriminator_stability")
    prev27 = view["previous_revision"]
    v27 = json.loads((ROOT / prev27["archive"]).read_text())
    assert view["revision"] == 28 and v27["revision"] == 27
    assert view_fingerprint(v27) == prev27["policy_fingerprint"]
    prev26 = v27["previous_revision"]
    v26 = json.loads((ROOT / prev26["archive"]).read_text())
    assert v26["revision"] == 26
    assert view_fingerprint(v26) == prev26["policy_fingerprint"]
    prev25 = v26["previous_revision"]
    v25 = json.loads((ROOT / prev25["archive"]).read_text())
    assert v25["revision"] == 25
    assert view_fingerprint(v25) == prev25["policy_fingerprint"]
    prev24 = v25["previous_revision"]
    assert prev24["revision"] == 24
    assert prev24["archive"] == "configs/forge/view-history/discriminator_stability-v24.json"
    v24 = json.loads((ROOT / prev24["archive"]).read_text(encoding="utf-8"))
    assert view_fingerprint(v24) == prev24["policy_fingerprint"]

    by_task = {a["task"]: a for a in view["assignments"]}
    for task_id in api_global_minima.TASKS:
        assert task_id in by_task
        assert by_task[task_id]["qualification_tier"] == 2
        assert by_task[task_id]["importance"] == "stretch"

    # Required assignments are 100% preserved from rev 24 through rev 26 (and retained in rev 27).
    req24 = [a["task"] for a in v24["assignments"] if a["importance"] == "required"]
    req26 = [a["task"] for a in v26["assignments"] if a["importance"] == "required"]
    req27 = [a["task"] for a in view["assignments"] if a["importance"] == "required"]
    assert req26 == req24
    assert set(req24) <= set(req27)

    gm_view = load_view(ROOT, "global_minima_stretch")
    assert gm_view["evidence_scope"] == "research_diagnostic"
    assert [a["task"] for a in gm_view["assignments"]] == list(api_global_minima.TASKS)

    case_ids = {c["id"] for c in api_conditionals.list_cases()}
    assert "api-global-minima-algebraic-net" in case_ids
    assert "api-global-minima-lp-polytope" in case_ids
