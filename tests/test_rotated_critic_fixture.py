"""Scientific controls, pretraining pair identity, and continuation of both evolving critics."""
from copy import deepcopy

import pytest
import torch

from benchmarks.toy_audit import api_rotated_critic as case
from experiments.forge.api import FormulationContext
from experiments.forge.state import state_digest


def _fixture():
    context = FormulationContext(recipe_preset="k3p", recipe_overrides=case.SPEC["resources"],
                                 prior=case.SPEC["prior"], prior_contract="recipe_owned_v1")
    return case.build_case(case.TASK_ID, components=context, max_steps=12)


def test_destructive_controls_discriminate_distinct_conditioning_failures():
    results = case.controls()
    assert all(row["passed"] is row["expected_pass"] for row in results.values())
    assert results["complement_reflection"]["failed_bounds"] == ["complement_arm_difference"]
    assert results["off_axis_shear"]["failed_bounds"] == ["max_weak_orthogonal_gain"]
    assert results["global_expansion"]["failed_bounds"] == ["max_bulk_singular_gain"]
    assert results["reversed_orientation"]["failed_bounds"] == ["min_weak_aligned_gain"]
    swapped = results["rotated_left_basis"]
    assert swapped["metrics"]["min_bulk_singular_gain"] == pytest.approx(1.)
    assert not swapped["passed"]


def test_observed_base_and_orthogonal_complement_match_init_and_regrade():
    pair = _fixture()
    initial = pair.initialization_evidence
    base = case.validate_initialization(initial)
    weak = torch.tensor(initial["weak_matrix"], dtype=torch.float64)
    # Independently form the pseudoeigenvalue equation for two signed Walsh directions.
    gram = weak.T @ weak
    for j, attenuation in enumerate(case.ATTENUATIONS):
        v = torch.tensor([(-1)**(i * j) / 8 for i in range(64)], dtype=torch.float64)
        assert torch.allclose(gram @ v, attenuation**2 * (base.T @ base @ v), atol=2e-8, rtol=0)
    result, witness = pair.observe()
    assert case.regrade_witness(initial, witness) == result["metrics"]
    assert result["metrics"]["mode_1_aligned_gain"] == pytest.approx(1/16)
    assert result["metrics"]["mode_2_aligned_gain"] == pytest.approx(1/8)
    with pytest.raises(ValueError, match="observed initial intervention"):
        case.regrade_witness({**initial, "weak_matrix": initial["healthy_matrix"]}, witness)
    with pytest.raises(ValueError, match="finite 64x64"):
        case.regrade_witness(initial, {**witness, "weak_matrix": [[float('nan')]]})


def test_fresh_pair_exact_resume_and_reject_mismatched_rng():
    pair = _fixture()
    pair.step()
    saved = deepcopy(pair.state_dict())
    pair.step()
    replica = _fixture()
    replica.load_state_dict(saved)
    replica.step()
    assert state_digest(replica.state_dict()) == state_digest(pair.state_dict())
    assert replica.observe()[1] == pair.observe()[1]
    torch.rand(1, generator=replica.arms["healthy"].latent_generator)
    with pytest.raises(ValueError, match="latent_generator"):
        replica.step()
