"""Verify the LP capture observes the evaluated object without drawing again."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.toy_audit import lp_trained_readout as readout


def test_capture_preserves_the_public_sample_and_evaluation_stream(tmp_path):
    stream = torch.Generator().manual_seed(81)
    trainer = SimpleNamespace(
        sample=lambda n, *, output_noise, generator: torch.randn(
            (n, 4), generator=generator
        )
    )
    fixture = SimpleNamespace(trainer=trainer, completed_steps=readout.STEPS[0])
    readout.capture(fixture, tmp_path)
    draws = trainer.sample(4096, output_noise=False, generator=stream)
    reference_stream = torch.Generator().manual_seed(81)
    expected = torch.randn((4096, 4), generator=reference_stream)
    assert torch.equal(draws, expected)
    assert torch.equal(stream.get_state(), reference_stream.get_state())
    path = tmp_path / f"joint-{readout.STEPS[0]}.npy"
    np.testing.assert_array_equal(np.load(path, allow_pickle=False), draws.numpy())
    with pytest.raises(FileExistsError):
        trainer.sample(4096, output_noise=False, generator=stream)


def test_capture_rejects_noisy_and_missing_stream_calls(tmp_path):
    trainer = SimpleNamespace(sample=lambda n, **kwargs: torch.zeros((n, 4)))
    fixture = SimpleNamespace(trainer=trainer, completed_steps=3000)
    readout.capture(fixture, tmp_path)
    for kwargs in (
        {"output_noise": True, "generator": torch.Generator()},
        {"output_noise": False},
        {"output_noise": False, "generator": torch.Generator(), "ema": True},
    ):
        with pytest.raises(ValueError, match="sampling contract"):
            trainer.sample(4096, **kwargs)
    assert not list(tmp_path.iterdir())


def test_replay_rejects_changed_prior_update_policy_using_the_same_recipe_name():
    import json

    path = readout.api_contract.ROOT / "reports/forge/lp-cost-pairing/unified-v18-cpu.json"
    original = json.loads(path.read_text())
    recipe = original["resolved_recipe"]
    recipe["prior_lr_mult"] = 0
    with pytest.raises(ValueError, match="resolved LP recipe"):
        readout.validate_acquisition({"recipe": recipe})
