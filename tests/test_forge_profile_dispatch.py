"""Native adapter dispatch and parent checks, with zero optimizer updates."""
from pathlib import Path
import shutil

import pytest
import torch
from torch import nn

from experiments.forge import adapters
from experiments.forge.planning import resolve_idea
from tests.retired_forge_fixtures import load_task_or_retired, restore_retired_configs

ROOT = Path(__file__).resolve().parents[1]


def task(name):
    return load_task_or_retired(name, ROOT)


def test_native_dispatch_applies_task_owned_public_initializers(tmp_path, monkeypatch):
    selected = task("grid100_affine_square_named_v1")
    captured = {}

    class Constructed(Exception):
        pass

    def stop(context, trainer, *args, **kwargs):
        captured.update(generator=type(trainer.G), identity=torch.equal(trainer.G.weight, torch.eye(2)),
            fourier=trainer.D.fourier, locations=list(trainer.prior.z.shape), sigma=float(trainer.prior.sigma),
            batch=context.recipe.batch_size, horizon=context.recipe.total_steps,
            methods={k: v["initializer"] for k, v in context.initialization.items()},
            steps=trainer.completed_steps)
        raise Constructed

    monkeypatch.setattr(adapters, "_Run", stop)
    request = {"candidate": {"prior": selected["execution"]["prior"]}, "protocol": {"seed": 0},
               "tasks": {selected["id"]: selected}}
    with pytest.raises(Constructed):
        adapters.run_task(request, {"task_id": selected["id"]}, tmp_path, "cpu")
    assert captured == {"generator": nn.Linear, "identity": True, "fourier": 3,
        "locations": [20000, 2], "sigma": pytest.approx(.025), "batch": 2048, "horizon": 7000,
        "methods": {"generator": "identity_linear_v1", "discriminator": "xavier_uniform_zero_bias_v1",
                    "prior": "sample_distributions_v1"}, "steps": 0}


def test_continuation_rejects_raw_parent_before_constructing_models(tmp_path, monkeypatch):
    selected = task("grid100_affine_square_named_v1_14k")
    parent = task("grid100")
    parent["id"] = selected["execution"]["continuation_of"]

    def forbidden(*args, **kwargs):
        raise AssertionError("invalid profile parent must fail before construction")

    monkeypatch.setattr(adapters, "_context", forbidden)
    request = {"candidate": {"prior": selected["execution"]["prior"]}, "protocol": {"seed": 0},
               "tasks": {selected["id"]: selected, parent["id"]: parent}}
    with pytest.raises(ValueError, match="matching profile"):
        adapters.run_task(request, {"task_id": selected["id"]}, tmp_path, "cpu")


def test_all_declared_profile_hosts_plan_without_changing_default_view(tmp_path):
    # Live host_profile_transfer retains only img_bars4_residual16_v2 as a profiled
    # diagnostic sentinel while keeping candidate_revision identical to default.
    live_req = resolve_idea(ROOT, "k3p", view_id="host_profile_transfer", through_tier=3,
                            execution_backend="cpu")
    assert not live_req["preflight_blockers"]
    assert all(not t["preflight_blockers"] for t in live_req["tasks"].values())
    live_profiled = {name for name, t in live_req["tasks"].items()
                     if any(k.endswith("_profile") for k in t["execution"])}
    assert live_profiled == {"img_bars4_residual16_v2"}
    assert not any(name.endswith("_affine_square_named_v1_14k") for name in live_req["tasks"])
    assert all(a["importance"] == "diagnostic" for a in live_req["view"]["assignments"] if a["task"] in live_profiled)
    live_default = resolve_idea(ROOT, "k3p", through_tier=3, execution_backend="cpu")
    assert not live_profiled & {a["task"] for a in live_default["view"]["assignments"] if a["qualification_tier"] <= 3}
    assert live_req["candidate_revision"] == live_default["candidate_revision"]

    # Replay the archived full 13-profiled-host view (v6 vs discriminator_stability v20)
    # in a private checkout so all 4 image, 6 vector and 3 native profile hosts stay checked.
    checkout = tmp_path / "checkout"
    for relative in live_default["source"]["files"]:
        target = checkout / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    shutil.copytree(ROOT / "configs/forge", checkout / "configs/forge", dirs_exist_ok=True)
    for relative in ("benchmarks/transfer_suite/plans/default_comparison.json",
                     "reports/transfer_suite/unadjusted/leading_profile.json",
                     "configs/toy100/constraints_simple_regularization.json"):
        target = checkout / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    restore_retired_configs(checkout, tasks=True, variants=False, views=False, overwrite=False)
    shutil.copyfile(ROOT / "configs/forge/view-history/host_profile_transfer-v6.json",
                    checkout / "configs/forge/views/host_profile_transfer.json")
    shutil.copyfile(ROOT / "configs/forge/view-history/discriminator_stability-v20.json",
                    checkout / "configs/forge/views/discriminator_stability.json")
    request = resolve_idea(checkout, "k3p", view_id="host_profile_transfer", through_tier=3,
                           execution_backend="cpu")
    assert not request["preflight_blockers"]
    assert all(not t["preflight_blockers"] for t in request["tasks"].values())
    profiled = {name for name, t in request["tasks"].items()
                if any(k.endswith("_profile") for k in t["execution"])}
    assert len(profiled) == 13  # Four image, six vector and three native parents.
    # The longer catalog variants retain their clock-free audit dependency and
    # do not enter this scheduled architecture-transfer view automatically.
    assert not any(name.endswith("_affine_square_named_v1_14k") for name in request["tasks"])
    assert all(a["importance"] == "diagnostic" for a in request["view"]["assignments"] if a["task"] in profiled)
    default = resolve_idea(checkout, "k3p", through_tier=3, execution_backend="cpu")
    assert not profiled & default["tasks"].keys()
    assert request["candidate_revision"] == default["candidate_revision"]
