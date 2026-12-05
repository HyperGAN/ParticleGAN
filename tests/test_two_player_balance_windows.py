from copy import deepcopy
from pathlib import Path

import pytest
import torch

from benchmarks.toy_audit import two_player_balance as probe
from experiments.forge import two_player_balance as adapter
from experiments.forge.contracts import read_json

ROOT = Path(__file__).resolve().parents[1]


def test_semantic_controls_and_unresolved_counterfactual():
    assert probe.controls() == adapter.EXPECTED_CONTROLS
    zero = torch.zeros(probe.PANEL, 2)
    measured = probe.influence(zero, zero, zero + 1e-6)
    assert not measured["movement_resolved"]
    # Earlier progress in the window cannot identify the last step's counterfactual.
    work = [{"critic_work": 1.0, "generator_work": 1.0}] * 3 + [{"critic_work": 0.5, "generator_work": 0.0}]
    assert probe.summarize(work, measured)["min_signed_work_share"] > 0.10
    with pytest.raises(ValueError, match="finite"):
        probe.influence(zero, zero, zero + float("nan"))


def test_declared_bounds_and_frozen_candidate():
    task = read_json(ROOT / f"configs/forge/tasks/{adapter.TASK}.json")
    candidate = read_json(ROOT / "configs/forge/ideas/t4-nash-v2.json")
    assert adapter.preflight(task, candidate, root=ROOT) == []
    context = adapter.context_for({"candidate": candidate, "protocol": {"seed": 0}}, task, "cpu")
    assert context.recipe.total_steps == 1600
    for changed in ("min_signed_work_share", "min_critic_influence_fraction"):
        altered = deepcopy(task)
        next(row for row in altered["evaluation"]["thresholds"] if row[0] == changed)[2] = 0.0
        with pytest.raises(ValueError, match="contract"):
            adapter.validate_task(altered)
