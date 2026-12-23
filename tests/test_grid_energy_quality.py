from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from benchmarks.toy_audit import grid_energy_quality as quality
from experiments.forge import grid_energy, grid_energy_meter
from experiments.forge.contracts import read_json


def meter_trace():
    """Controlled counter and occupancy observations; never physical evidence."""
    pid = 1234
    samples = [
        {
            "seconds": float(i),
            "compute": {str(pid): 8192},
            "graphics": {},
            "active": [pid] if i > 3 else [],
            "display_active": 0,
            "gpu_utilization": 0,
        }
        for i in range(30)
    ]
    return {
        "backend": "nvmlDeviceGetTotalEnergyConsumption",
        "gpu_name": grid_energy_meter.BOARD,
        "gpu_uuid": "GPU-test",
        "cuda_uuid": "GPU-test",
        "driver": "test",
        "cuda": "test",
        "pytorch": "test",
        "pid": pid,
        "occupancy": samples,
        "idle": [
            {"millijoules": 0, "seconds": 0.1},
            {"millijoules": 100000, "seconds": 2.1},
        ],
        "start": {"millijoules": 110000, "seconds": 3},
        "checkpoints": [
            {"step": step, "seconds": float(i + 4), "millijoules": 210000 + i * 100000}
            for i, step in enumerate(quality.SCHEDULE)
        ],
    }


def test_counter_and_streak_readings():
    controls = quality.controls()
    assert controls["cheap_correct"]["gross_joules_to_quality"] == 3000
    assert controls["expensive_correct"]["gross_joules_to_quality"] == 6500
    assert controls["cheap_collapsed"]["sustained_quality"] == 0
    assert controls["cheap_collapsed"]["gross_joules_to_quality"] is None
    assert controls["relapse"]["confirmation_step"] == quality.SCHEDULE[22]
    assert controls["late_acquisition"] == controls["relapse"]
    meter = meter_trace()
    idle_w = grid_energy_meter.audit(meter, quality.SCHEDULE)
    assert idle_w == 50.0
    q = quality.quality(np.resize(quality.CENTERS, (quality.SAMPLES, 2)))
    curve = [dict(q, step=step) for step in quality.SCHEDULE]
    result = quality.result(curve, meter, idle_w)
    assert result == {
        "sustained_quality": 1,
        "confirmation_step": 209,
        "gross_joules_to_quality": 500.0,
        "dynamic_joules_to_quality": 250.0,
    }
    assert grid_energy.grade({}, {"live": result})["status"] == "PASS"
    assert (
        grid_energy.grade({}, {"live": controls["cheap_collapsed"]})["status"] == "FAIL"
    )
    assert (
        grid_energy.grade({}, {"live": controls["expensive_correct"]})["status"]
        == "FAIL"
    )


@pytest.mark.parametrize(
    "damage",
    [
        "foreign_compute",
        "foreign_engine",
        "display",
        "graphics_drift",
        "idle_activity",
        "idle_short",
        "wrong_board",
        "flat_counter",
        "fallback",
        "nonmonotone",
        "no_own_activity",
        "poll_gap",
        "no_drain",
        "missing_tick",
    ],
)
def test_unusable_meter(damage):
    meter = meter_trace()
    sample = meter["occupancy"][1]
    if damage == "foreign_compute":
        sample["compute"]["987"] = 12
    elif damage == "foreign_engine":
        sample["active"] = [987]
    elif damage == "display":
        sample["display_active"] = 1
    elif damage == "graphics_drift":
        sample["graphics"]["11"] = 3000000
    elif damage == "idle_activity":
        sample["gpu_utilization"] = 1
    elif damage == "idle_short":
        meter["idle"][1]["seconds"] = 1.2
    elif damage == "wrong_board":
        meter["cuda_uuid"] = "GPU-other"
    elif damage == "flat_counter":
        meter["checkpoints"][2]["millijoules"] = meter["checkpoints"][1]["millijoules"]
    elif damage == "fallback":
        meter["backend"] = "nvml_power_fallback"
    elif damage == "nonmonotone":
        meter["checkpoints"][2]["millijoules"] = 4
    elif damage == "no_own_activity":
        for row in meter["occupancy"]:
            row["active"] = []
    elif damage == "poll_gap":
        del meter["occupancy"][5:9]
    elif damage == "no_drain":
        meter["occupancy"] = meter["occupancy"][:-3]
    elif damage == "missing_tick":
        meter["checkpoints"].pop()
    with pytest.raises((grid_energy_meter.Unavailable, ValueError)):
        grid_energy_meter.audit(meter, quality.SCHEDULE)


def test_contract_preflight_for_registered_recipe():
    root = Path(__file__).resolve().parents[1]
    task = read_json(root / "configs/forge/tasks/grid25_energy_to_quality.json")
    candidate = read_json(root / "configs/forge/ideas/unified-v16.json")
    assert grid_energy.preflight(task, candidate, root=root) == []
    changed = deepcopy(task)
    changed["evaluation"]["thresholds"][-1][-1] += 2
    assert grid_energy.preflight(changed, candidate, root=root)
    raw = grid_energy.run(
        {"candidate": candidate, "protocol": {"seed": 0}}, task, root, "cpu"
    )
    assert raw["gate_status"] == "BLOCKED"


@pytest.mark.parametrize(
    ("bad_checks", "joules_per_check", "confirmation", "primary", "secondary", "energy"),
    [
        ([], 1200, 209, 1, 1, 1),              # exactly 6,000 J
        ([0], 1000, 250, 1, 0, 1),             # primary boundary
        ([0, 1], 500, 292, 0, 0, 1),           # still passes the energy diagnostic
        ([17], 100, 959, 0, 0, 1),             # late relapse erases early credit
        ([23], 100, None, 0, 0, 0),            # final miss
        ([], 1201, 209, 0, 0, 0),              # on time but over budget
    ],
)
def test_convergence_stretch(bad_checks, joules_per_check, confirmation, primary, secondary, energy):
    root = Path(__file__).resolve().parents[1]
    task = read_json(root / "configs/forge/tasks/grid25_convergence_efficiency.json")
    good = quality.quality(np.resize(quality.CENTERS, (quality.SAMPLES, 2)))
    bad = quality.quality(np.zeros((quality.SAMPLES, 2)))
    curve = [dict(bad if i in bad_checks else good, step=step) for i, step in enumerate(quality.SCHEDULE)]
    meter = meter_trace()
    for i, reading in enumerate(meter["checkpoints"], 1):
        reading["millijoules"] = meter["start"]["millijoules"] + 1000 * i * joules_per_check
    metrics = grid_energy.measured_metrics(task, curve, meter, idle_w=50)
    result = grid_energy.grade(task, {"live": metrics})
    assert result["status"] == ("PASS" if primary else "FAIL")
    assert result["metrics"]["energy_quality_pass"] == energy
    assert result["metrics"]["confirmed_by_250"] == primary
    assert result["metrics"]["confirmed_by_209"] == secondary
    assert metrics["confirmation_step"] == confirmation
    assert metrics["terminal_quality"] == curve[-1]
    if confirmation is None:
        assert metrics["sustained_from_step"] is None
        assert metrics["seconds_to_confirmation"] is None
    else:
        i = quality.SCHEDULE.index(confirmation)
        assert metrics["sustained_from_step"] == quality.SCHEDULE[i - 4]
        assert metrics["seconds_to_confirmation"] == i + 1
    with pytest.raises(ValueError, match="schedule"):
        grid_energy.measured_metrics(task, curve[:-1], meter, idle_w=50)


def test_convergence_stretch_contract_and_view():
    from experiments.forge.adapters import adapter_preflight
    from experiments.forge.views import load_view, view_fingerprint

    root = Path(__file__).resolve().parents[1]
    task = read_json(root / "configs/forge/tasks/grid25_convergence_efficiency.json")
    physical = read_json(root / "configs/forge/tasks/grid25_energy_to_quality.json")
    assert task["execution"] == physical["execution"]
    assert task["resources"] == physical["resources"]
    candidate = read_json(root / "configs/forge/ideas/unified-v16.json")
    assert adapter_preflight(task, candidate, root=root) == []
    for key in ("thresholds", "secondary_thresholds"):
        changed = deepcopy(task)
        changed["evaluation"][key][-1][-1] += 1
        assert adapter_preflight(changed, candidate, root=root)
    assert grid_energy.run({"candidate": candidate, "protocol": {"seed": 0}}, task, root, "cpu")["gate_status"] == "BLOCKED"
    view = load_view(root, "discriminator_stability")
    v27 = read_json(root / view["previous_revision"]["archive"])
    assert view_fingerprint(v27) == view["previous_revision"]["policy_fingerprint"]
    v26 = read_json(root / v27["previous_revision"]["archive"])
    assert view_fingerprint(v26) == v27["previous_revision"]["policy_fingerprint"]
    before = read_json(root / v26["previous_revision"]["archive"])
    assert view_fingerprint(before) == v26["previous_revision"]["policy_fingerprint"]
    added = [a for a in v26["assignments"] if a["task"] == task["id"]]
    assert [(a["qualification_tier"], a["importance"]) for a in added] == [(2, "stretch")]
    assert [a for a in v26["assignments"] if a not in added] == before["assignments"]
    assert any(a["task"] == task["id"] and a["qualification_tier"] == 2 and a["importance"] == "stretch" for a in view["assignments"])


def test_cpu_trainer_checkpoint_rejects_a_substituted_gpu_meter(tmp_path):
    """A GPU trace and worker label cannot change where the saved trainer ran."""
    import torch

    from experiments.forge.artifacts import save_provenance_checkpoint
    from experiments.forge.contracts import atomic_json, file_hash
    from lib.toy_models import SimpleMLPDiscriminator, SimpleMLPGenerator

    root = Path(__file__).resolve().parents[1]
    task = read_json(root / "configs/forge/tasks/grid25_energy_to_quality.json")
    candidate = read_json(root / "configs/forge/ideas/unified-v16.json")
    ctx = grid_energy.context_for(
        {"candidate": candidate, "protocol": {"seed": 0}}, task, "cpu"
    )
    g = ctx.construct(
        lambda: SimpleMLPGenerator(z_dim=2, hidden_dim=128, n_hidden=3, out_dim=2),
        component="generator",
    )
    d = ctx.construct(
        lambda: SimpleMLPDiscriminator(in_dim=2, hidden_dim=128, n_hidden=3, fourier=2),
        component="discriminator",
    )
    trainer = ctx.build_trainer(g, d, max_steps=1000)
    data = ctx.streams.generator(
        "data", component="target", purpose="training", device="cpu"
    )
    trainer.step(grid_energy.sample_grid25_target(128, data))
    state = ctx.state_dict()
    assert state["trainer"]["device"] == "cpu"
    checkpoint = save_provenance_checkpoint(
        tmp_path, state, completed_steps=trainer.completed_steps
    )
    atomic_json(tmp_path / "meter.json", meter_trace())
    torch.save([], tmp_path / "grid-samples.pt")
    (tmp_path / "goal.gif").write_bytes(b"GIF")
    result = {
        "recipe": ctx.recipe.to_dict(),
        "observed_contract": {"compute": {"backend": "cuda"}},
    }
    evidence = {
        "executed_scoring_weights": "live",
        "physical_grade_available": True,
        "provenance_checkpoint": checkpoint,
        "meter_sha256": file_hash(tmp_path / "meter.json"),
        "panels": {"sha256": file_hash(tmp_path / "grid-samples.pt")},
        "actual_training_gif": {"sha256": file_hash(tmp_path / "goal.gif")},
    }
    assert grid_energy.verify(task, result, evidence, candidate, tmp_path) == (
        "INVALID",
        "CPU-trained checkpoint cannot be paired with a GPU counter",
    )
