"""Counterexamples for measuring paired paths of the actual public generator."""
import json
from pathlib import Path

import pytest
import torch

from benchmarks.toy_audit import api_paired_arc as arc
from benchmarks.toy_audit.api_interpolation import build_models_for_spec
from experiments.forge.api import task_formulation_context
from experiments.forge.planning import load_idea

ROOT = Path(__file__).resolve().parents[1]


def test_paired_counterexamples():
    cases = arc.controls()
    assert all(row["passed"] is row["expected_pass"] for row in cases.values())
    for name in ("reflected_interiors", "reversed_interiors", "permuted_pair_interiors"):
        assert set(cases[name]["failed_bounds"]) == {"max_paired_position_error", "max_paired_step_error"}
    assert cases["alternating_small_displacements"]["failed_bounds"] == ["max_paired_step_error"]
    assert set(cases["identical_endpoints"]["failed_bounds"]) == {"endpoint_bins", "wide_pair_count"}
    assert cases["nonfinite_interior"]["metrics"]["finite_fraction"] < 1


def test_actual_path_measurements_and_model_damage():
    # The old task supplies identical networks, rows, recipe resolution and initialization.
    t = json.loads((ROOT / "configs/forge/tasks/interp_sparse_arc.json").read_text())
    ctx = task_formulation_context(load_idea(ROOT, "bispf-optimized-v1"), t, {"seed": 0})
    def model(i):
        return build_models_for_spec(arc.SPEC, z_dim=2)[i]
    g = ctx.construct(lambda: model(0), component="generator")
    d = ctx.construct(lambda: model(1), component="discriminator")
    trainer = ctx.build_trainer(g, d, max_steps=900)
    trainer.step(torch.randn(128, 2, generator=torch.Generator().manual_seed(489)))
    observed, witness = arc.observe(trainer, generator=trainer.eval_generator)
    assert arc.regrade_witness(witness) == observed["metrics"]
    witness["paths"][0][0] = [98.0, 99.0]
    with pytest.raises(ValueError, match="endpoints disagree"):
        arc.regrade_witness(witness)
    with torch.no_grad():
        for param in trainer.G.parameters():
            param.zero_()
    _, damaged = arc.observe(trainer, generator=trainer.eval_generator)
    assert not torch.as_tensor(witness["endpoints"]).equal(torch.as_tensor(damaged["endpoints"]))
    assert torch.count_nonzero(torch.tensor(damaged["paths"])) == 0
    assert arc.regrade_witness(damaged)["endpoint_bins"] == 0
