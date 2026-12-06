"""Counterexamples to attributing sample quality or partial memory counts to optimizer behavior."""
from types import SimpleNamespace

import pytest
import torch

from benchmarks.toy_audit import api_aligned_laws_45 as aligned
from benchmarks.toy_audit import api_four_laws_4 as four_laws
from tests.forge_isolation_controls import require_contextual_if_accepted


@pytest.mark.parametrize("task_version", ["v2", "v3"])
def test_twin_quality_gates_cannot_detect_permuted_correspondence(task_version):
    rng = torch.Generator().manual_seed(0)
    if task_version == "v2":
        task_id = "fl_law42_deep_resbn_and_conv1x1_v2"
        scorer = four_laws.score_fl_law42_deep_resbn_and_conv1x1_v2
        points = four_laws.sample_target_for_kind(task_id, 1024, rng)
    else:
        task_id = "fl_law4_cond_resbn_conv1x1_v3"
        scorer = aligned.score_fl_law4_cond_resbn_conv1x1_v3
        points = aligned.sample_resbn32_target(1024, rng)

    permuted = points.roll(1, dims=0)
    assert (points - permuted).square().mean().sqrt() > 0.1
    observed = scorer(points, samples_conv1x1=permuted, reference=points)
    assert scorer(points, samples_conv1x1=points, reference=points)["passed"]
    require_contextual_if_accepted(task_id, "preserve_operator_and_norm_realization_parity", observed["passed"])


def test_conv_state_counter_misses_nested_optimizer_buffers():
    # Optimizer.state and state_dict both support nested state. These identical
    # tensor allocations differ only in the dictionary path holding the buffer.
    generator = torch.nn.Linear(8, 8, bias=False)
    critic = torch.nn.Linear(8, 8, bias=False)
    opt_g = torch.optim.SGD(generator.parameters(), lr=0.01)
    fixture = SimpleNamespace(G=generator, D=critic, opt_g=opt_g,
                              opt_d=torch.optim.SGD(critic.parameters(), lr=0.01))
    buffer = torch.zeros(1024)
    state = opt_g.state[generator.weight]
    state["history"] = buffer
    assert aligned.measure_optimizer_state_bytes_per_param(fixture) == 32.0
    state["history"] = {"buffer": buffer}
    assert opt_g.state_dict()["state"][0]["history"]["buffer"].numel() == 1024
    task_id = "fl_law5_energy_action_frontier"
    op, cap = next((op, bound) for metric, op, bound in aligned.THRESHOLDS[task_id]
                   if metric == "conv_opt_state_bytes_per_param")
    assert op == "<=" and 32.0 > cap
    measured = aligned.measure_optimizer_state_bytes_per_param(fixture)
    require_contextual_if_accepted(task_id, "minimize_per_step_compute_and_memory_overhead", measured <= cap)
