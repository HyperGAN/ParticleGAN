"""Regression tests for pair identification, common random draws and exact resumption."""
from copy import deepcopy

import pytest
import torch

from benchmarks.toy_audit import api_matched_codebook as cb
from experiments.forge.api import FormulationContext
from experiments.forge.state import state_digest


def fixture():
    context = FormulationContext(recipe_preset="k3p", recipe_overrides=cb.SPEC["resources"],
                                 prior=cb.SPEC["prior"], prior_contract="recipe_owned_v1")
    return cb.build_case(cb.TASK_ID, components=context, max_steps=16)


def test_paired_controls_discriminate_shared_atoms_and_mass():
    controls = cb.oracle_controls()
    assert all(row["passed"] is row["expected_pass"] for row in controls.values())
    intersection = controls["disjoint_missing_atoms"]
    assert intersection["metrics"]["zero_atom_recall"] == intersection["metrics"]["jitter_atom_recall"] == 62 / 64
    assert intersection["failed_bounds"] == ["shared_atom_recall >= 0.96"]
    assert controls["opposite_mass_shifts"]["failed_bounds"] == ["cross_endpoint_mass_tv <= 0.1"]
    assert controls["nonfinite_jitter"]["failed_bounds"] == ["min_finite_fraction == 1.0"]


def test_data_draws_retain_atom_identity_and_exact_jitter_scale():
    rng = torch.Generator().manual_seed(2468)
    exact, jitter, labels = cb.paired_draw(128, rng)
    weights, centers, sigma, _ = cb.noisy_codebook_parameters()
    replay = torch.Generator().manual_seed(2468)
    expected_labels = torch.multinomial(weights, 128, replacement=True, generator=replay)
    noise = torch.randn((128, 2), generator=replay)
    assert torch.equal(labels, expected_labels)
    assert torch.equal(exact, centers[labels])
    assert torch.equal(jitter, exact + (cb.DELTA * cb.SPEC["jitter_ratios"][1]) * noise)
    assert sigma == cb.DELTA * cb.SPEC["jitter_ratios"][1]


def test_independent_checkpointed_endpoints_and_observation():
    pair = fixture()
    for key in ("G", "D", "prior"):
        a, b = [getattr(trainer, key) for trainer in pair.arms.values()]
        assert state_digest(a.state_dict()) == state_digest(b.state_dict())
        assert not set(map(id, a.parameters())) & set(map(id, b.parameters()))
    pair.step()
    pair.observe(n=128)
    checkpoint = deepcopy(pair.state_dict())
    pair.step()
    result = pair.observe(n=128)
    replica = fixture()
    replica.load_state_dict(checkpoint)
    assert replica.endpoint_receipt()["atoms"] == checkpoint["last_observation"]["atoms"]
    replica.step()
    assert replica.observe(n=128)["metrics"] == result["metrics"]
    assert replica.endpoint_receipt() == pair.endpoint_receipt()
    assert state_digest(pair.state_dict()) == state_digest(replica.state_dict())
    malformed = {**checkpoint, "endpoints": {"zero": checkpoint["endpoints"]["zero"]}}
    with pytest.raises(ValueError, match="missing an endpoint"):
        replica.load_state_dict(malformed)


def test_divergent_latent_stream_invalidates_pair():
    pair = fixture()
    torch.rand(1, generator=pair.arms["jitter"].latent_generator)
    with pytest.raises(ValueError, match="latent_generator"):
        pair.step()
