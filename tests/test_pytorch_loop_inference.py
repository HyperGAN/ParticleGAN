"""Run the API guide's component-loop export and restore in separate processes."""

import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from particlegan import ParticlePrior
from tests.api_docs import python_blocks

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name, overrides, log_every, message", [
    ("ddgan", {"num_classes": 2}, 1, "model='gan'"),
    ("gan", {"conditioning": "ucd", "num_classes": 2}, 1, "conditioning='scalar'"),
    ("ae_gan", {}, 1, "encoder_mode='none'"),
    ("e22", {}, 1, "finite total_steps"),
    ("gan", {}, 0, "log-every"),
])
def test_component_loop_rejects_unsupported_inputs_before_building_models(
        name, overrides, log_every, message, monkeypatch):
    from examples import pytorch_loop
    from particlegan import get_recipe

    recipe = get_recipe(name, **overrides)
    monkeypatch.setattr(pytorch_loop, "make_generator", lambda _: pytest.fail("unexpected model construction"))
    with pytest.raises(ValueError, match=message):
        pytorch_loop.train(recipe, log_every=log_every)


def test_component_loop_export_restores_fixed_particle_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    export, = python_blocks("### Export the example generator and prior")
    restore, = python_blocks("### Restore the example for inference")
    (tmp_path / "export.py").write_text(export, encoding="utf-8")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        writer = runpy.run_path("export.py")
    with torch.inference_mode():
        latent, _ = writer["ema_prior"].sample(64, fixed_first_n=True)
        expected = writer["ema_g"](latent)
    torch.save(expected, "expected.pt")

    verify = """
assert samples.shape == (64, 2) and torch.isfinite(samples).all()
assert not G.training and not prior.training
with torch.inference_mode():
    latent, _ = prior.sample(64, fixed_first_n=True)
    assert torch.equal(G(latent), torch.load("expected.pt", weights_only=True))
"""
    (tmp_path / "restore.py").write_text(restore + verify, encoding="utf-8")
    subprocess.run(
        [sys.executable, "restore.py"], check=True, cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""},
    )

    # A missing buffer can leave all inference samples unchanged. Require a strict load.
    state = torch.load("model.pt", weights_only=True)
    del state["prior"]["moment_tether_count"]
    torch.save(state, "model.pt")
    with torch.random.fork_rng(devices=[]), pytest.raises(RuntimeError, match="moment_tether_count"):
        runpy.run_path("restore.py")


def test_component_loop_draws_one_training_batch_per_update(monkeypatch):
    from examples.pytorch_loop import train
    from particlegan import get_recipe

    draws = []
    sample = ParticlePrior.sample

    def record_draw(self, batch_size, *args, **kwargs):
        if self.training:
            draws.append(batch_size)
        return sample(self, batch_size, *args, **kwargs)

    monkeypatch.setattr(ParticlePrior, "sample", record_draw)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        train(get_recipe(total_steps=2, batch_size=16))
    assert draws == [16, 16]
