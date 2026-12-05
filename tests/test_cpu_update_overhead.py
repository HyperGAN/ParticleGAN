import json
from copy import deepcopy
from pathlib import Path

import torch

from benchmarks.toy_audit import cpu_update_overhead as probe
from experiments.forge import cpu_update_overhead as adapter
from experiments.forge.views import grade_result

ROOT = Path(__file__).resolve().parents[1]


def test_resident_state_counts_underlying_bytes_once():
    p = torch.zeros(8)
    moment = torch.zeros(16)
    second = torch.zeros(4, dtype=torch.float64)
    state = {"nested": [moment[::2], (moment, {"second": second})], "included_parameter_view": p[3:]}
    assert probe.resident_bytes(state, p) == 96


def test_real_profiles_and_frozen_recipe_grade(tmp_path):
    task = json.loads((ROOT / "configs/forge/tasks/cpu_update_overhead.json").read_bytes())
    candidate = json.loads((ROOT / "configs/forge/ideas/recipe-prior-refactor-r1r2-v1.json").read_bytes())
    original_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        raw = adapter.run({"candidate": candidate, "protocol": {"seed": 0}}, task, tmp_path, "cpu")

        def grade(result, selected=candidate):
            return grade_result(task, result, candidate=selected, artifact_dir=tmp_path)["status"]

        assert grade(raw) in {"PASS", "FAIL"}
        result = raw["evidence"]
        assert result["observations"][-1]["population_mse"] < .9 * result["initial_error"]
        profiles = result["profiles"]
        assert profiles["28-extra_mm"]["dense_mm_flops"] == 16 * probe.WIDTH**3
        assert profiles["28-temporary"]["peak_extra_bytes"] > 8.1 * probe.PARAMS
        assert profiles["28-nested"]["resident_bytes"] - profiles["28-actual"]["resident_bytes"] == 16 * probe.PARAMS
        assert grade(raw, {}) == "INCOMPLETE"
        wrong = deepcopy(candidate)
        wrong["recipe_overrides"]["lr"] /= 2
        assert grade(raw, wrong) == "INVALID"
        forged = deepcopy(raw)
        forged["evidence"]["live"]["peak_extra_bytes_per_param"] = 0
        assert grade(forged) == "INVALID"
        forged = deepcopy(raw)
        forged["evidence"]["profiles"]["28-nested"]["resident_bytes"] //= 2
        assert grade(forged) == "INVALID"
        (tmp_path / "12-actual.json").write_text("{}")
        assert grade(raw) == "INVALID"
        (tmp_path / "12-actual.json").unlink()
        assert grade(raw) == "INCOMPLETE"
    finally:
        torch.set_num_threads(original_threads)
