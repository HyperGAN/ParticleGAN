"""Contract, continuation, and semantic-control tests for the 3 Tier-4 roadmap Forge adapters."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from benchmarks.toy_audit import api_bigan_continuous as api_bigan
from benchmarks.toy_audit import api_cgan_overlap as api_cgan
from experiments.forge import bigan_continuous as forge_bigan
from experiments.forge import cgan_overlap as forge_cgan
from experiments.forge.preflight import task_preflight
from experiments.forge.state import state_digest
from experiments.forge.vectorprofiles import STRETCH_VECTOR_HOSTS
from experiments.forge.views import load_tasks
from ops.formulaic_coverage import STRETCH_FIXTURE_TASKS
from particlegan import MoGParticlePrior, unwrap_prior

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _idea(name: str) -> dict:
    return json.loads((ROOT / f"configs/forge/ideas/{name}.json").read_text())


def _prefix_task(task: dict, steps: int = 2, observations: int = 2) -> dict:
    prefix = deepcopy(task)
    prefix["id"] = task["id"] + "-software-prefix"
    prefix["execution"]["steps"] = steps
    prefix["execution"]["host_definition"]["steps"] = steps
    prefix["evaluation"]["observations"] = observations
    return prefix


def test_cgan_and_bigan_removed_from_blocked_stretch_lists():
    assert "cgan_overlapping_classes" not in STRETCH_VECTOR_HOSTS
    assert "ring16_bigan_continuous" not in STRETCH_VECTOR_HOSTS
    assert "cgan_overlapping_classes" not in STRETCH_FIXTURE_TASKS
    assert "ring16_bigan_continuous" not in STRETCH_FIXTURE_TASKS
    assert STRETCH_VECTOR_HOSTS == STRETCH_FIXTURE_TASKS


@pytest.mark.parametrize("task_id", ["model_misgan_four_mode", "cgan_overlapping_classes", "ring16_bigan_continuous"])
@pytest.mark.parametrize("idea_id", ["axiom-v6", "unified-v15", "bispf-optimized-quintic-v1"])
def test_preflight_admits_all_three_roadmap_tasks_for_public_recipes(task_id: str, idea_id: str):
    tasks = load_tasks(ROOT)
    task = tasks[task_id]
    blockers = task_preflight(task, _idea(idea_id), {}, root=ROOT, tasks=tasks)
    assert blockers == [], f"{task_id} blocked for {idea_id}: {blockers}"


def test_projection_ucd_discriminator_matches_projection_exactly():
    d = api_cgan.ProjectionUCDDiscriminator(x_dim=2, num_classes=4, hidden=64)
    x = torch.randn(32, 2)
    y = torch.randint(0, 4, (32,))
    scores, logits = d(x, y)
    expected = d.projection(x, y)
    assert scores.shape == (32,)
    assert logits.shape == (32, 4)
    assert torch.allclose(scores, expected, atol=1e-6)


def test_cgan_overlap_validate_and_fail_closed_controls():
    tasks = load_tasks(ROOT)
    task = tasks["cgan_overlapping_classes"]
    forge_cgan.validate_task(task, root=ROOT)

    bad_prior = deepcopy(task)
    bad_prior["execution"]["prior"]["sigma"] = 0.0
    with pytest.raises(ValueError, match="mog prior"):
        forge_cgan.validate_task(bad_prior, root=ROOT)

    bad_thresh = deepcopy(task)
    bad_thresh["evaluation"]["thresholds"][0] = ["classes_covered", "==", 3]
    with pytest.raises(ValueError, match="thresholds"):
        forge_cgan.validate_task(bad_thresh, root=ROOT)

    bad_source = deepcopy(task)
    bad_source["evaluation"]["sources"]["benchmarks/toy_audit/api_cgan_overlap.py"] = "0" * 64
    with pytest.raises(ValueError, match="source binding"):
        forge_cgan.validate_task(bad_source, root=ROOT)


def test_bigan_continuous_validate_and_fail_closed_controls():
    tasks = load_tasks(ROOT)
    task = tasks["ring16_bigan_continuous"]
    forge_bigan.validate_task(task, root=ROOT)

    bad_prior = deepcopy(task)
    bad_prior["execution"]["prior"]["kind"] = "particle_cloud"
    with pytest.raises(ValueError, match="mog prior"):
        forge_bigan.validate_task(bad_prior, root=ROOT)

    bad_thresh = deepcopy(task)
    bad_thresh["evaluation"]["thresholds"][3] = ["recon_rmse", "<=", 0.50]
    with pytest.raises(ValueError, match="thresholds"):
        forge_bigan.validate_task(bad_thresh, root=ROOT)

    bad_source = deepcopy(task)
    bad_source["evaluation"]["sources"]["benchmarks/toy_audit/api_bigan_continuous.py"] = "0" * 64
    with pytest.raises(ValueError, match="source binding"):
        forge_bigan.validate_task(bad_source, root=ROOT)

    controls = api_bigan.bigan_continuous_oracle_controls()
    assert controls["oracle_clean"]["passed"] is True
    assert controls["discrete_center_recon"]["passed"] is False
    assert "recon_rmse" in controls["discrete_center_recon"]["failed_bounds"]
    assert controls["scrambled_mode_consistency"]["passed"] is False
    assert "mode_consistency" in controls["scrambled_mode_consistency"]["failed_bounds"]


@pytest.mark.parametrize("idea_id", ["axiom-v6", "unified-v15", "bispf-optimized-quintic-v1"])
def test_cgan_overlap_public_components_checkpoint_exact_continuation_and_damage(idea_id: str):
    tasks = load_tasks(ROOT)
    task = _prefix_task(tasks["cgan_overlapping_classes"], steps=3, observations=2)
    req = {"candidate": _idea(idea_id), "protocol": {"seed": 0}}
    ctx1 = forge_cgan.cgan_overlap_context(req, task, "cpu", root=ROOT, allow_software_prefix=True)
    f1 = api_cgan.CGANOverlapFixture(device="cpu", seed=0, recipe_name=None, max_steps=3, components=ctx1)
    assert type(unwrap_prior(f1.prior)) is MoGParticlePrior
    assert isinstance(f1.D, api_cgan.ProjectionUCDDiscriminator)

    f1.step()
    saved = f1.state_dict()
    frozen = state_digest(saved)
    f1.step()
    expected = state_digest(f1.state_dict())

    ctx2 = forge_cgan.cgan_overlap_context(req, task, "cpu", root=ROOT, allow_software_prefix=True)
    f2 = api_cgan.CGANOverlapFixture(device="cpu", seed=0, recipe_name=None, max_steps=3, components=ctx2)
    # Reject incompatible legacy version without mutating live weights.
    bad = deepcopy(saved)
    bad["version"] = "cgan-overlap-v1"
    before_bad = state_digest(f2.state_dict())
    with pytest.raises(ValueError, match="incompatible"):
        f2.load_state_dict(bad)
    assert state_digest(f2.state_dict()) == before_bad

    f2.load_state_dict(saved)
    assert state_digest(f2.state_dict()) == frozen
    f2.step()
    assert state_digest(f2.state_dict()) == expected

    # Deliberate weight damage to live generator must be detected by scorer.
    with torch.no_grad():
        for p in f2.G.parameters():
            p.zero_()
    obs = f2.observe(n=512, seed=None)
    assert obs["passed"] is False
    assert "classes_covered" in obs["failed_bounds"]


@pytest.mark.parametrize("idea_id", ["axiom-v6", "unified-v15", "bispf-optimized-quintic-v1"])
def test_bigan_continuous_unassisted_exact_continuation_and_no_host_cycle_hack(idea_id: str, monkeypatch):
    tasks = load_tasks(ROOT)
    task = _prefix_task(tasks["ring16_bigan_continuous"], steps=3, observations=2)
    req = {"candidate": _idea(idea_id), "protocol": {"seed": 0}}
    ctx1 = forge_bigan.bigan_continuous_context(req, task, "cpu", root=ROOT, allow_software_prefix=True)
    assert ctx1.recipe.joint_reconstruction_weight == 0.0
    f1 = api_bigan.ContinuousBiGANFixture(device="cpu", seed=0, recipe_name=None, max_steps=3, components=ctx1)
    assert type(unwrap_prior(f1.prior)) is MoGParticlePrior
    assert not hasattr(f1, "cycle_weight")

    # Semantic control: when recipe.joint_reconstruction_weight == 0, host MUST NOT call joint_reconstruction_loss.
    def _forbidden_recon(*args, **kwargs):
        raise AssertionError("unassisted BiGAN invoked reconstruction loss despite joint_reconstruction_weight == 0")

    monkeypatch.setattr(type(f1.recipe), "joint_reconstruction_loss", _forbidden_recon)

    u1 = f1.step()
    assert "joint_reconstruction" not in u1
    saved = f1.state_dict()
    frozen = state_digest(saved)
    f1.step()
    expected = state_digest(f1.state_dict())

    ctx2 = forge_bigan.bigan_continuous_context(req, task, "cpu", root=ROOT, allow_software_prefix=True)
    f2 = api_bigan.ContinuousBiGANFixture(device="cpu", seed=0, recipe_name=None, max_steps=3, components=ctx2)
    bad = deepcopy(saved)
    bad["version"] = "bigan-legacy-v0"
    before_bad = state_digest(f2.state_dict())
    with pytest.raises(ValueError, match="incompatible"):
        f2.load_state_dict(bad)
    assert state_digest(f2.state_dict()) == before_bad

    f2.load_state_dict(saved)
    assert state_digest(f2.state_dict()) == frozen
    f2.step()
    assert state_digest(f2.state_dict()) == expected

    # Deliberate encoder/generator weight damage must fail reconstruction & coverage.
    with torch.no_grad():
        for p in f2.E.parameters():
            p.zero_()
        for p in f2.G.parameters():
            p.zero_()
    obs = f2.observe(n=512, seed=None)
    assert obs["passed"] is False
    assert "modes" in obs["failed_bounds"]
    assert "recon_rmse" in obs["failed_bounds"]


@pytest.mark.parametrize(
    ("task_id", "runner"),
    [
        ("cgan_overlapping_classes", forge_cgan.run),
        ("ring16_bigan_continuous", forge_bigan.run),
    ],
)
def test_forge_adapter_software_prefix_run_produces_valid_receipt_and_gif(task_id: str, runner, tmp_path: Path):
    tasks = load_tasks(ROOT)
    task = _prefix_task(tasks[task_id], steps=2, observations=2)
    req = {"candidate": _idea("axiom-v6"), "protocol": {"seed": 0}}
    receipt = runner(req, task, tmp_path / task_id, "cpu")
    ev = receipt["evidence"]
    assert ev["guards"]["all_finite"] is True
    assert ev["guards"]["hooks_exercised"] is True
    assert ev["guards"]["unintended_rng_deviations"] == 0
    assert ev["guards"]["optimizer_updates"]["generator"] == 2
    assert ev["guards"]["optimizer_updates"]["discriminator"] == 2
    assert ev["guards"]["optimizer_updates"]["prior"] == 2
    if task_id == "ring16_bigan_continuous":
        assert ev["guards"]["optimizer_updates"]["encoder"] == 2
    assert Path(ev["actual_training_gif"]["path"]).is_file()
    assert len(ev["observations"]) == 2
    # Must grade cleanly to PASS or FAIL (never INVALID or INCOMPLETE) on prefix evidence.
    # For prefix tasks, grade_result calls validate_task(task) without allow_software_prefix,
    # so verify exact receipt shape and contract payload directly.
    assert ev["live"]["step"] == 2
    assert ev["scoring_weights"] == "live"
