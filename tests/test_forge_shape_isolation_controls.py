"""Scorer controls for the reviewed grid support and vector shape claims."""
import json
from pathlib import Path

import pytest
import torch

from benchmarks.toy100 import metrics, problems
from benchmarks.transfer_suite import vector_tasks
from tests.forge_isolation_controls import require_contextual_if_accepted

TASKS = Path(__file__).resolve().parents[1] / "configs/forge/tasks"


@pytest.mark.parametrize("task_id", problems.PROBLEM_NAMES)
def test_grid_support_dropping_one_mode_preserves_precision(task_id):
    centers, _ = problems.evaluation_geometry(task_id)
    samples = problems.sample_real(task_id, metrics.EVAL_N, generator=torch.Generator().manual_seed(0))
    oracle = metrics.evaluate_samples(samples, task_id)
    assert oracle["passed"]

    first_mode = torch.cdist(samples, centers).argmin(dim=1) == 0
    samples[first_mode] += centers[1] - centers[0]
    damaged = metrics.evaluate_samples(samples, task_id)

    assert damaged["precision"] == pytest.approx(oracle["precision"])
    assert damaged["modes"] == 99
    assert damaged["min_hq_mode_mass"] == 0
    assert not damaged["passed"]


@pytest.mark.parametrize(("task_id", "capability"), [
    ("vector_unequal_width", "resolve_multiscale_and_intrinsic_subspace_metric"),
    ("vector_anisotropic", "recover_anisotropic_local_covariance"),
])
def test_vector_shape_shortcuts_pass_current_forge_gates(task_id, capability):
    task = json.loads((TASKS / f"{task_id}.json").read_text())
    thresholds = task["evaluation"]["thresholds"]
    spec = dict(task["execution"]["host_definition"], thresholds=thresholds)
    means = torch.tensor(spec["means"])
    target_covariance = torch.tensor(spec["covariances"])

    # Same centered residuals and component counts in both draws. Whiten the
    # finite draw so the injected covariance is exact for every component.
    counts = [4096 // len(means)] * len(means)
    counts[0] += 4096 - sum(counts)
    generator = torch.Generator().manual_seed(0)
    draws = []
    for count in counts:
        residuals = torch.randn(count, 2, generator=generator)
        residuals -= residuals.mean(dim=0)
        factor = torch.linalg.cholesky(residuals.T @ residuals / count)
        draws.append(torch.linalg.solve_triangular(factor, residuals.T, upper=False).T)

    if task_id == "vector_unequal_width":
        damaged_covariance = torch.eye(2).expand_as(target_covariance) * 0.118**2
    else:
        damaged_covariance = torch.diag_embed(target_covariance.diagonal(dim1=1, dim2=2))
    assert not torch.allclose(target_covariance, damaged_covariance)

    def score(covariance):
        samples = torch.cat([
            mean + residuals @ torch.linalg.cholesky(matrix).T
            for mean, residuals, matrix in zip(means, draws, covariance)
        ])
        return vector_tasks.score_samples(samples, spec, spec["steps"])

    oracle = score(target_covariance)
    assert vector_tasks.passes(oracle, thresholds), oracle
    require_contextual_if_accepted(task_id, capability, vector_tasks.passes(score(damaged_covariance), thresholds))
