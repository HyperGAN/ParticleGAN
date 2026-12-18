"""CPU-only unit tests for the Colab 2-GPU slider-laws runner."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.slider_laws import colab_run


def test_allocation_ladder_auto_orders_bf16_2gpu_then_1gpu_then_t4_fp32() -> None:
    ladder = colab_run.build_allocation_ladder("auto", workers=2)
    tiers = [(a.gpu_tier, a.target_workers, a.expect_bf16) for a in ladder]
    assert tiers == [
        ("L4", 2, True),
        ("A100", 2, True),
        ("H100", 2, True),
        ("G4", 2, True),
        ("L4", 1, True),
        ("A100", 1, True),
        ("H100", 1, True),
        ("G4", 1, True),
        ("T4", 1, False),
    ]


def test_allocation_ladder_require_bf16_excludes_t4() -> None:
    ladder = colab_run.build_allocation_ladder("auto", workers=2, require_bf16=True)
    assert all(a.expect_bf16 and a.gpu_tier != "T4" for a in ladder)
    with pytest.raises(ValueError, match="require-bf16"):
        colab_run.build_allocation_ladder("T4", workers=1, require_bf16=True)


def test_allocation_ladder_pinned_gpu_never_crosses_tiers() -> None:
    ladder = colab_run.build_allocation_ladder("L4", workers=2)
    assert len(ladder) == 1
    assert ladder[0].gpu_tier == "L4"
    assert ladder[0].target_workers == 2
    assert ladder[0].expect_bf16 is True

    t4_ladder = colab_run.build_allocation_ladder("T4", workers=2)
    assert len(t4_ladder) == 1
    assert t4_ladder[0].gpu_tier == "T4"
    assert t4_ladder[0].target_workers == 1
    assert t4_ladder[0].expect_bf16 is False


def test_assert_cohort_homogeneity_accepts_matched_and_rejects_mixed() -> None:
    l4_a = {"gpu_name": "NVIDIA L4", "compute_cap": "8.9", "bf16_native": True}
    l4_b = {"gpu_name": "NVIDIA L4", "compute_cap": "8.9", "bf16_native": True}
    cohort = colab_run.assert_cohort_homogeneity([l4_a, l4_b], expected_tier="L4", expect_bf16=True)
    assert cohort["precision_cohort"] == "bf16_channels_last"
    assert cohort["gpu_name"] == "NVIDIA L4"

    t4 = {"gpu_name": "Tesla T4", "compute_cap": "7.5", "bf16_native": False}
    cohort_t4 = colab_run.assert_cohort_homogeneity([t4], expected_tier="T4", expect_bf16=False)
    assert cohort_t4["precision_cohort"] == "fp32"

    # Reject mixed L4 + A100 pool
    a100 = {"gpu_name": "NVIDIA A100-SXM4-40GB", "compute_cap": "8.0", "bf16_native": True}
    with pytest.raises(RuntimeError, match="Cohort mismatch"):
        colab_run.assert_cohort_homogeneity([l4_a, a100], expected_tier="L4", expect_bf16=True)

    # Reject precision mismatch (T4 reported when BF16 expected)
    with pytest.raises(RuntimeError, match="Precision cohort mismatch"):
        colab_run.assert_cohort_homogeneity(
            [{"gpu_name": "NVIDIA L4", "compute_cap": "7.5", "bf16_native": False}],
            expected_tier="L4",
            expect_bf16=True,
        )


def test_parse_vm_provenance_extracts_json() -> None:
    noisy = (
        "[vm] cloning...\n"
        'VM_PROVENANCE_JSON={"bf16_native": true, "compute_cap": "8.9", "gpu_name": "NVIDIA L4"}\n'
        "[vm] Bootstrap complete\n"
    )
    rec = colab_run.parse_vm_provenance(noisy)
    assert rec["gpu_name"] == "NVIDIA L4"
    assert rec["bf16_native"] is True


def test_local_cpu_env_forces_empty_cuda_visible_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    env = colab_run._local_cpu_env({"FOO": "bar"})
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["FOO"] == "bar"


def test_cli_dry_run_emits_plan_without_colab(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    rc = colab_run.main(
        [
            "--gpu",
            "auto",
            "--workers",
            "2",
            "--experiments",
            "2,3,6,4,5,1,7",
            "--run-dir",
            str(tmp_path / "dry"),
            "--dry-run",
        ]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["gpu_mode"] == "auto"
    assert plan["experiments"] == ["2", "3", "6", "4", "5", "1", "7"]
    assert plan["tail_command"].startswith("tail -f ")
    assert plan["allocation_ladder"][0]["gpu_tier"] == "L4"
    assert plan["allocation_ladder"][0]["target_workers"] == 2
    assert plan["allocation_ladder"][-1]["gpu_tier"] == "T4"
    assert plan["recipe"] == "unified_v20"
    assert plan["seed"] == 0
    assert not (tmp_path / "dry").exists()


def test_parse_experiments_strips_exp_prefix() -> None:
    assert colab_run.parse_experiments_arg("exp2, 3, exp1, 2") == ["2", "3", "1"]
    assert colab_run.parse_shards_arg("exp2,exp1;3,exp6") == [["2", "1"], ["3", "6"]]


def test_aggregate_downloaded_results_builds_merged_leaderboard(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    exp1_dir = run_dir / "results" / "exp_1"
    exp1_dir.mkdir(parents=True)
    exp1_doc = {
        "schema_version": 1,
        "experiment_id": "exp1",
        "title": "Exp 1 Lockdown",
        "laws": ["law4"],
        "verdict": {
            "status": "CONFIRMED_FAIL",
            "summary": "1B locked step_scale=0.15",
            "primary_outcomes": {"1B": "FAIL"},
            "control_outcomes": {"1A": "PASS"},
        },
        "arms": {},
    }
    (exp1_dir / "exp1.json").write_text(json.dumps(exp1_doc), encoding="utf-8")
    cohort = {
        "gpu_tier": "L4",
        "gpu_name": "NVIDIA L4",
        "compute_cap": "8.9",
        "precision_cohort": "bf16_channels_last",
        "workers": [{"worker_name": "w1"}],
    }
    task_records = [
        {
            "exp_id": "1",
            "worker_name": "w1",
            "slot_index": 1,
            "gpu_tier": "L4",
            "gpu_name": "NVIDIA L4",
            "precision_cohort": "bf16_channels_last",
            "run_rc": 0,
            "download_rc": 0,
            "elapsed_seconds": 12.3,
            "local_dir": str(exp1_dir),
            "extracted_files": ["exp1.json"],
        }
    ]
    summary = colab_run.aggregate_downloaded_results(run_dir, cohort=cohort, task_records=task_records)
    assert summary["all_rc_zero"] is True
    assert "exp1" in summary["results"]
    assert (run_dir / "combined_summary.json").is_file()
    assert (run_dir / "summary.md").is_file()
    assert (run_dir / "leaderboard.md").is_file()
    assert "CONFIRMED_FAIL" in (run_dir / "leaderboard.md").read_text(encoding="utf-8")

