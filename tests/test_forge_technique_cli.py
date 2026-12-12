from experiments.forge.__main__ import parser
import json

import pytest


def test_inventory_cli_defaults_discover_all_techniques_through_all_tiers():
    args = parser().parse_args(["inventory", "run"])
    assert args.stage == "run"
    assert args.view == "discriminator_stability"
    assert args.through_tier == 3
    assert args.gpus == "0,1"
    assert str(args.campaign) == "configs/forge/campaigns/technique-inventory-word-split-v1.json"


def test_techniques_cli_regeneration_selects_compute_without_execution_options():
    args = parser().parse_args([
        "techniques", "--device", "cuda", "--output", "reports/forge/technique-inventory"
    ])
    assert args.command == "techniques"
    assert args.device == "cuda"
    assert str(args.output) == "reports/forge/technique-inventory"


def test_inventory_compiles_boards_once_after_all_attempts(monkeypatch, tmp_path):
    from experiments.forge import __main__ as cli, knowledge, queue, technique_inventory

    events = []

    class FakeQueue:
        def __init__(self, root, *, report_root, on_completion):
            self.on_completion = on_completion

    def run(root, queue_root, *, queue, **options):
        for _ in range(3):
            events.append("receipt")
            if queue.on_completion:
                queue.on_completion()
        return {"stage": "drained"}

    monkeypatch.setattr(queue, "Queue", FakeQueue)
    monkeypatch.setattr(technique_inventory, "run_inventory", run)
    monkeypatch.setattr(knowledge, "compile_memory", lambda root: events.append("compile"))
    monkeypatch.setattr(cli, "emit", lambda result: None)
    cli.main(["--root", str(tmp_path), "inventory", "run", "--gpus", "cpu"])
    assert events == ["receipt", "receipt", "receipt", "compile"]


def test_view_and_goal_cli_flags_are_interchangeable_and_probe_runs_without_study(capsys):
    from experiments.forge import __main__ as cli
    assert parser().parse_args(["board", "--view", "quality_coverage"]).goal == "quality_coverage"
    assert parser().parse_args(["plan", "k3p", "--goal", "quality_coverage"]).view == "quality_coverage"
    assert parser().parse_args(["recall", "--view", "discriminator_stability"]).goal == "discriminator_stability"
    rc = cli.main(["probe", "k3p", "--task", "gaussian1d_smoke_v2", "--override", "lr=0.0005"])
    assert rc == 0
    out = capsys.readouterr().out
    assert '"cohort": "exploratory_probe"' in out
    assert '"training_launched": false' in out


@pytest.mark.parametrize("full_provenance", [False, True])
def test_recall_cli_full_provenance_is_explicit(tmp_path, monkeypatch, capsys, full_provenance):
    from experiments.forge import __main__ as cli, knowledge
    from experiments.forge.contracts import atomic_json

    source = {"digest": "frozen-source", "origin_commit": "frozen-commit",
              "files": {"scientific-source.py": "a" * 64}}
    atomic_json(tmp_path / "reports/forge/records/negative.json", {
        "schema_version": 1, "record_id": "negative", "candidate_id": "candidate",
        "source": source, "conclusion": "Failed the held quality gate.",
        "evidence_scope": "historical", "task_results": [],
    })
    monkeypatch.setattr(knowledge, "freshness", lambda root: {"status": "CURRENT"})
    arguments = ["--root", str(tmp_path), "recall", "--query", "candidate"]
    if full_provenance:
        arguments.append("--full-provenance")
    assert cli.main(arguments) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["matches_total"] == output["shown"] == 1
    match = output["matches"][0]
    assert match["conclusion"] == "Failed the held quality gate."
    assert match["exact_identity_match"] and match["source"]["digest"] == "frozen-source"
    if full_provenance:
        assert match["source"] == source
    else:
        assert "files" not in match["source"] and match["source"]["file_count"] == 1


def test_candidate_recall_distinguishes_missing_records_from_related_and_active_work(tmp_path, monkeypatch, capsys):
    from experiments.forge import __main__ as cli
    from experiments.forge import knowledge
    from experiments.forge.contracts import atomic_json

    monkeypatch.setattr(knowledge, "freshness", lambda root: {"status": "CURRENT"})
    atomic_json(tmp_path / "configs/forge/ideas/unified-v20.json", {"id": "unified-v20"})
    for candidate, goal in [("unified-v2", "stability"), ("unified-v20", "other")]:
        atomic_json(tmp_path / f"reports/forge/records/{candidate}.json", {
            "schema_version": 1, "record_id": f"readout-{candidate}", "candidate_id": candidate,
            "goal": goal, "evidence_scope": "historical",
        })
    for name, candidate, control in [
        ("direct", "unified-v20", "original"),
        ("control", "another", "unified-v20"),
        ("unrelated", "unified-v2", "original"),
    ]:
        atomic_json(tmp_path / f"configs/forge/studies/{name}.json", {
            "id": name, "candidate": candidate, "control": {"candidate_id": control},
            "status": "ready", "scope": {"view": "stability"},
        })
    args = ["--root", str(tmp_path), "recall", "--query", "unified-v20", "--goal", "stability", "--limit", "1"]
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert next(iter(result)) == "candidate_lookup"
    lookup = result["candidate_lookup"]
    assert lookup["candidate_id"] == "unified-v20"
    assert "No exact candidate record" in lookup["message"]
    assert lookup["inventory"] == "reports/forge/technique-inventory.md"
    assert lookup["selection"] == "configs/forge/selections/family-current-v1.json"
    assert lookup["evidence_guide"] == "docs/forge-research-memory.md"
    assert lookup["exact_records"] == result["matches_total"] == result["shown"] == 0
    assert result["matches"] == []
    assert result["related_matches_total"] == 1
    assert result["related_matches"][0]["candidate_id"] == "unified-v2"
    assert result["in_flight_total"] == 2
    assert {item["study_id"] for item in result["in_flight"]} == {"direct", "control"}

    assert cli.main([*args, "--as-topic"]) == 0
    broad = json.loads(capsys.readouterr().out)
    assert "candidate_lookup" not in broad
    assert broad["matches"] == result["related_matches"]
    assert broad["in_flight_total"] == 3


def test_declared_configuration_beats_an_exact_study_id_with_a_different_candidate(tmp_path, monkeypatch, capsys):
    from experiments.forge import __main__ as cli
    from experiments.forge import knowledge
    from experiments.forge.contracts import atomic_json

    monkeypatch.setattr(knowledge, "freshness", lambda root: {"status": "CURRENT"})
    atomic_json(tmp_path / "configs/forge/configurations/solver.json", {"id": "solver"})
    for record, candidate, study in [("first", "another", "solver"), ("second", "solver", "other")]:
        atomic_json(tmp_path / f"reports/forge/records/{record}.json", {
            "schema_version": 1, "record_id": record, "candidate_id": candidate, "study_id": study,
            "evidence_scope": "historical",
        })
    assert cli.main(["--root", str(tmp_path), "recall", "--query", "solver", "--limit", "1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["candidate_lookup"]["exact_records"] == result["matches_total"] == result["shown"] == 1
    assert result["matches"][0]["candidate_id"] == "solver"
    assert result["matches"][0]["exact_identity_match"]
    assert result["matches"][0]["evidence_scope"] == "historical"
    assert result["related_matches_total"] == 1 and not result["related_matches"]
