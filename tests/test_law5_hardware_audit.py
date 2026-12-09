"""Source-bound physical eligibility and controls for old energy evidence."""
import json
from copy import deepcopy

import pytest

from experiments.forge.law5_hardware_audit import (
    FRONTIER,
    ROOT,
    audit,
    frontier_measurement,
    r256_measurement,
)


def _load(relative):
    return json.loads((ROOT / relative).read_bytes())


def test_base_pass_and_real_counter_can_lack_eligible_hardware_gate():
    receipt = _load("reports/forge/technique-receipts/f17ba30dc9724349b776e9be93a77fdc.json")
    row = next(t for t in receipt["task_results"] if t["task_id"] == FRONTIER)
    task = _load(f"configs/forge/tasks/{FRONTIER}.json")
    from experiments.forge.aligned_laws_adapter import evaluate_cohort_energy_gate

    published_gate = evaluate_cohort_energy_gate(task["evaluation"], row["cost"]["energy"])
    assert published_gate["nvml_energy_gate_status"] == "PASS"
    original = frontier_measurement(row, task)
    assert original["base_grade"] == "PASS"
    assert original["whole_task_joules_at_sustained_step"] == pytest.approx(1057.247)
    assert original["action_ceiling_verdict"] is None
    assert original["reported_conv64_joules_per_update"] is None

    # Explicit synthetic eligibility and numerical controls use the same recorded quality row.
    row = deepcopy(row)
    e = row["cost"]["energy"]
    e["idle_power_watts"] = 30.0
    assert frontier_measurement(row, task)["action_ceiling_verdict"] == "PASS"
    low_budget = deepcopy(task)
    low_budget["evaluation"]["energy_gate_profiles"]["NVIDIA L4"]["max_joules_to_sustained_pass"] = 100
    assert frontier_measurement(row, low_budget)["action_ceiling_verdict"] == "FAIL"
    for change in ({"contended": True}, {"contended": None}, {"gpu_name": "unprofiled"},
                   {"joules_to_sustained_pass": 1.0}, {"checkpoint_joules": {}}, {"energy_backend": None}, {"sustained_pass_step": 42}):
        test = deepcopy(row)
        test["cost"]["energy"].update(change)
        assert frontier_measurement(test, task)["action_ceiling_verdict"] is None
    row["evaluator_summary"]["terminal_passed"] = 1
    assert frontier_measurement(row, task)["action_ceiling_verdict"] is None


def test_r256_metered_window_requires_correct_units_idle_source_workload_and_device():
    doc = _load("reports/forge/studies/axiom-v4-l4-energy-benchmark.json")
    candidate = "axiom-v4"
    arm = doc["energy_benchmark"][candidate]
    assert not r256_measurement(doc, candidate, arm)["blockers"]
    for field, bad in (("contended", True), ("source_commit", "ambiguous+overlay"),
                       ("gpu_name", "NVIDIA RTX A6000"), ("gpu_util_before", [25, 50]),
                       ("spec", {"image_size": 64}), ("nvml_energy_total_joules", None),
                       ("idle_power_watts", 0), ("measured_steps", 49), ("joules_per_step", .5)):
        test = deepcopy(arm)
        location = (test if field in test else test["dcgan_r256"] if field in test["dcgan_r256"]
                    else test["dcgan_r256"]["sustained_uninstrumented"])
        location[field] = bad
        assert r256_measurement(doc, candidate, test)["blockers"], field


def test_archived_views_share_one_payload_and_distinct_source_groups_stay_separate(tmp_path):
    inputs = (
        f"configs/forge/tasks/{FRONTIER}.json",
        "reports/forge/records/readout-4073c1be2458b0743355360e.json",
        "reports/forge/records/readout-764d61e41d9a536ae8f20b45.json",
        "reports/forge/studies/rtx-a6000-v14-v15-axiom-v5-energy-benchmark.json",
    )
    for rel in inputs:
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / rel).read_bytes())
    result = audit(tmp_path)
    assert sorted(result["source_files_sha256"]) == sorted(inputs)
    shared = [r for r in result["frontier"] if r["candidate"] == "unified-v17" and r["gpu"] == "NVIDIA RTX A6000"]
    assert len(shared) == 1
    assert len(shared[0]["publications"]) == 2
    assert all(row["action_ceiling_verdict"] is None for row in result["frontier"])
    axiom = [g for g in result["r256_comparisons"] if "axiom-v5" in g["candidates"]]
    assert len(axiom) == 1 and axiom[0]["candidates"] == ["axiom-v5", "unified-v15"]
    assert all(row["equals_mean_times_step"] and not row["checkpoint_counter_supplied"]
               for row in result["profiler_quality_estimates"])
