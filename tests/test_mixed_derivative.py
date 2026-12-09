from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmarks.toy_audit.api_aligned_laws_123 import sample_sprites_target
from experiments.forge import mixed_derivative as probe
from experiments.forge.state import state_digest
from particlegan.k3p import CriticPenalty

ROOT = Path(__file__).resolve().parents[1]
TASK = json.loads((ROOT / "configs/forge/tasks/mixed_derivative_r1r2.json").read_text())
CANDIDATE = json.loads((ROOT / "configs/forge/ideas/recipe-prior-refactor-r1r2-v1.json").read_text())
REQUEST = {"candidate": CANDIDATE, "protocol": {"seed": 0}}


@pytest.fixture
def arithmetic():
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]), sdpa_kernel(SDPBackend.MATH):
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


def batch(run):
    data = run.context.streams.generator("data", component="target", purpose="training", device="cpu")
    return sample_sprites_target(run.context.recipe.batch_size, data)


def test_reference_against_analytic_weighted_nonlinear_gradient():
    class Quadratic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([1.25, -0.75], dtype=torch.float64))
            self.bias = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float64))

        def forward(self, x):
            return (self.weight * x.square()).sum(1) + self.bias

    model = Quadratic()
    real = torch.tensor([[1., 3.], [0., 2.]], dtype=torch.float64)
    fake = torch.tensor([[-2., 1.], [1., 0.]], dtype=torch.float64)
    coeff = 0.25
    weights = (0.3, 0.7)
    target = 4 * coeff * model.weight * (weights[0] * real.square().mean(0) + weights[1] * fake.square().mean(0))
    expected = torch.cat((target.detach(), torch.zeros(1, dtype=torch.float64)))
    exact, independent = probe.reference(model, real, fake, coeff, weights)
    torch.testing.assert_close(exact, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(independent, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(("damage", "failed"), [
    ("positive", []), ("100x", ["gradient_norm_ratio", "relative_gradient_error"]),
    ("reversed", ["gradient_cosine", "relative_gradient_error"]),
    ("detached", ["gradient_cosine", "gradient_norm_ratio", "relative_gradient_error"]),
])
def test_observer_grades_the_actual_returned_training_scalar(tmp_path, monkeypatch, arithmetic, damage, failed):
    actual = CriticPenalty.__call__

    def damaged(self, *args, **kwargs):
        original = actual(self, *args, **kwargs)
        if damage == "detached":
            return original.detach()
        return original * {"positive": 1., "100x": 100., "reversed": -1.}[damage]

    monkeypatch.setattr(CriticPenalty, "__call__", damaged)
    run = probe.build_run(REQUEST, TASK, tmp_path, "cpu")
    with probe.observe_penalty(run) as tap:
        run.step(batch(run))
    values = probe.metrics(tap.observation["terms"])
    assert values["reference_relative_error"] <= probe.REFERENCE_TOLERANCE
    assert probe.failures(values) == failed
    assert run.rng_audits == [{"changed_streams": [], "unintended_streams": [], "unintended_rng_deviations": 0}]


def test_observation_preserves_full_update_and_fresh_continuation(tmp_path, arithmetic):
    plain = probe.build_run(REQUEST, TASK, tmp_path / "plain", "cpu")
    for _ in range(6):
        plain.step(batch(plain))
    saved = deepcopy(plain.context.state_dict())
    restored = probe.build_run(REQUEST, TASK, tmp_path / "restored", "cpu")
    restored.context.load_state_dict(saved)
    with probe.observe_penalty(restored):
        restored.step(batch(restored))
    plain.step(batch(plain))
    assert state_digest(restored.context.state_dict()) == state_digest(plain.context.state_dict())


def test_task_and_reference_contract_rejects_missing_bounds_or_impossible_geometry():
    assert probe.preflight(TASK, CANDIDATE, root=ROOT) == []
    for key, value in (("sources", {}), ("thresholds", probe.THRESHOLDS[:1]), ("minimum_stable_checks", 1)):
        changed = deepcopy(TASK)
        changed["evaluation"][key] = value
        assert probe.preflight(changed, CANDIDATE, root=ROOT)
    with pytest.raises(ValueError, match="inconsistent"):
        probe.metrics({"reference_norm": 2., "measured_norm": 1., "inner_product": 2.,
                       "difference_norm": 0., "reference_check_norm": 0.})


def test_source_bound_regrade_restores_compact_weights_and_rejects_conflicting_evidence():
    from experiments.forge.views import grade_result

    receipt = json.loads((ROOT / "reports/forge/mixed-derivative-fidelity/receipt.json").read_text())
    packet = receipt["grade_input"]
    assert receipt["original_grade"]["status"] == "INCOMPLETE"
    assert grade_result(TASK, packet) == receipt["corrected_grade"]
    assert receipt["corrected_grade"]["status"] == "PASS"
    for name in ("reg_real_weight", "reg_fake_weight"):
        assert name not in packet["recipe"]  # public encoder omits the neutral weight
        inconsistent = deepcopy(packet)
        inconsistent["field_ownership"]["recipe_fields"][name]["value"] = 2.
        assert grade_result(TASK, inconsistent)["status"] == "INVALID"
        del inconsistent["field_ownership"]["recipe_fields"][name]
        assert grade_result(TASK, inconsistent)["status"] == "INCOMPLETE"
    for change in ("weights", "reference", "randomness"):
        damaged = deepcopy(packet)
        pair = damaged["evidence"]["comparisons"][-1]
        if change == "weights":
            pair["weights"][1] = 0.5
        elif change == "reference":
            pair["terms"]["reference_check_norm"] = 1.
        else:
            damaged["evidence"]["rng_audits"][-1]["changed_streams"] = ["training"]
        assert grade_result(TASK, damaged)["status"] == "INVALID"


def test_regrade_rejects_a_changed_recipe_with_unchanged_measured_gradients():
    from experiments.forge.views import grade_result

    receipt = json.loads((ROOT / "reports/forge/mixed-derivative-fidelity/receipt.json").read_text())
    packet = receipt["grade_input"]
    wrong_label = deepcopy(packet)
    wrong_label["recipe"]["critic_formulation"] = "ka2"
    verdict = grade_result(TASK, wrong_label)
    assert verdict["status"] == "INVALID" and "canonical" in verdict["reasons"][0]

    inactive = deepcopy(packet)
    inactive["recipe"]["reg_coeff"] = 0.
    verdict = grade_result(TASK, inactive)
    assert verdict["status"] == "INVALID" and "active" in verdict["reasons"][0]

    changed_contract = deepcopy(packet)
    changed_contract["observed_contract"] = {"resolved_recipe": deepcopy(packet["recipe"])}
    changed_contract["recipe"]["lr"] *= 2
    verdict = grade_result(TASK, changed_contract)
    assert verdict["status"] == "INVALID" and "observed execution" in verdict["reasons"][0]
