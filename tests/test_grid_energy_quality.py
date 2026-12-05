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
