"""Check that each Forge illustration describes the task it accompanies."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from experiments.forge.experiment_docs import generate_mermaid_diagram
from experiments.forge.experiment_svg import infer_diagram_kind, render_task_svg

CONFIGS = Path(__file__).resolve().parents[1] / "configs/forge"


def _load(name):
    task = json.loads((CONFIGS / "tasks" / f"{name}.json").read_text(encoding="utf-8"))
    doc = json.loads((CONFIGS / "task-documentation" / f"{name}.json").read_text(encoding="utf-8"))
    return task, doc


def _diagrams(name):
    task, doc = _load(name)
    assert infer_diagram_kind(task) == doc["diagram_kind"] != "dcgan_scaling"
    root = ET.fromstring(render_task_svg(task, doc))
    labels = " | ".join(node.text for node in root.findall("{*}text"))
    flow = generate_mermaid_diagram(task, doc)
    assert "no image-quality gate" not in labels.lower()
    assert "Mock uniform" not in flow
    return labels, flow


@pytest.mark.parametrize("name", ["cap_finite_sample_critic_memorization", "cap_cond_finite_sample_memorization"])
def test_critic_capacity_and_data_are_separate_controls(name):
    labels, flow = _diagrams(name)
    for tag, size, data, bound in (
        ("A", "Large", "Fresh stream", "45"),
        ("B", "Small", "256 fixed images", "55"),
        ("C", "Large", "256 fixed images", "45"),
    ):
        setup = f"{tag} | {size} critic | {data}"
        assert setup in labels
        assert labels.partition(setup)[2].partition("Feature FID ≤ ")[2].startswith(bound)
        source = "fresh data" if tag == "A" else data
        assert f"{tag} · {size} critic, {source}" in flow
    conditional = name == "cap_cond_finite_sample_memorization"
    assert ("D(x, c)" in flow) == conditional
    assert ("color correlation ≥ 0.65" in labels) == conditional
    assert "r_v ≤ 0.55" in labels and "r_v ≤ 0.45" in labels


def test_small_batch_control_keeps_the_same_critic():
    labels, flow = _diagrams("cap_small_batch_critic_generalization")
    for data, batch in (("Fresh stream", 4), ("256 fixed images", 4), ("256 fixed images", 2)):
        assert f"{data} | Batch of {batch}" in labels
        assert f"{data}, B={batch}" in flow
    assert "Small critic" not in labels + flow


@pytest.mark.parametrize(("name", "labels", "nodes"), [
    ("bn_dcgan_rgb32_b256_diagnostic", ("Batch of 256", "Feature FID ≤ 55", "Final 3 checks"),
     ("BatchNorm critic", "Record latency separately")),
    ("cpu_update_overhead", ("4 warmup updates", "3 blocks of 8 updates", "State ≤ 8.1"),
     ("Dense regression", "Verify progress and replay")),
    ("fl_law5_energy_action_frontier", ("25 grid modes", "60%", "64×64 RGB", "bytes per parameter ≤ 8"),
     ("Grid, 1000 updates", "RGB, 100 updates", "Separate energy grade")),
    ("grid25_energy_to_quality", ("4,096 clean draws", "6,000 J", "including idle power"),
     ("Confirm at check 5", "gross joules at confirmation")),
    ("grid25_convergence_efficiency", ("6,000 J", "by update 250", "update 209"),
     ("Confirm at check 5", "gross joules and update deadline")),
])
def test_quality_cost_and_energy_questions_match_the_contract(name, labels, nodes):
    svg, flow = _diagrams(name)
    for label in labels:
        assert label in svg
    for node in nodes:
        assert node in flow


@pytest.mark.parametrize("suffix", ["b64", "r64", "r256", "w128"])
def test_dcgan_scaling_uses_declared_workload(suffix):
    task, doc = _load(f"dcgan_performance_{suffix}")
    perf = task["execution"]["performance"]
    assert infer_diagram_kind(task, doc) == "dcgan_scaling"
    svg, flow = render_task_svg(task, doc), generate_mermaid_diagram(task, doc)
    for diagram in (svg, flow):
        assert f'{perf["image_size"]}×{perf["image_size"]} RGB' in diagram
        assert f'width {perf["base_channels"]}' in diagram
    assert f'Batch of {perf["batch_size"]}' in svg
    assert f'B={perf["batch_size"]}' in flow
    assert "no image-quality gate" in svg
    assert f'{perf["warmup_updates"]} warmup and {perf["measured_updates"]} measured' in flow


def test_diagrams_reject_misleading_scaling_annotation():
    task, doc = _load("cap_finite_sample_critic_memorization")
    for render in (render_task_svg, generate_mermaid_diagram):
        with pytest.raises(ValueError, match="DCGAN performance workload"):
            render(task, {**doc, "diagram_kind": "dcgan_scaling"})
    task, doc = _load("dcgan_performance_b64")
    del task["execution"]["performance"]
    with pytest.raises(ValueError, match="DCGAN performance workload"):
        render_task_svg(task, doc)


def test_diagram_reads_bound_from_task():
    task, doc = _load("cap_finite_sample_critic_memorization")
    next(row for row in task["evaluation"]["thresholds"] if row[0] == "arm_b_feature_fid")[2] = 53.75
    assert "Feature FID ≤ 53.75" in render_task_svg(task, doc)
