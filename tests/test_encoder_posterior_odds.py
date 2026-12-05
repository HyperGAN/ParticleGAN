from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
import torch

from benchmarks.toy_audit import encoder_posterior_odds as measure
from experiments.forge import encoder_posterior_odds as adapter


ROOT = Path(__file__).resolve().parents[1]
TASK = json.loads((ROOT / f"configs/forge/tasks/{adapter.TASK}.json").read_text())


def test_likelihood_matches_independent_normal_and_swap():
    means = torch.tensor([[[0.0, 1.5], [1.0, -1.0]], [[1.0, 1.0], [-1.0, 1.0]]])
    x = torch.tensor([[0.3, 0.6], [-0.5, 0.4]])
    expected = torch.distributions.Normal(means.double(), 0.8).log_prob(x[:, None, :]).sum(-1).softmax(1)[:, 0]
    observed = measure.likelihood_probability(x, means, 0.8)
    torch.testing.assert_close(observed, expected)
    torch.testing.assert_close(measure.likelihood_probability(x, means.flip(1), 0.8), 1 - expected)


def test_hidden_branch_damage_preserves_marginal_and_cycle():
    # Each pair of labels decodes to exactly the same point. A nuisance sign
    # swaps within-pair odds in balanced directions without changing G(E(x)).
    dictionary = torch.tensor([[-1., 0.], [-1., 0.], [1., 0.], [1., 0.]])
    rows = torch.tensor([[0, 1], [0, 1], [2, 3], [2, 3]])
    means = dictionary[rows]
    x = torch.tensor([[-1., -.01], [-1., .01], [1., -.01], [1., .01]])
    reference = measure.likelihood_probability(x, means, 0.03)
    exact = torch.zeros(4, 4).scatter_(1, rows, .5)
    damaged = torch.zeros_like(exact).scatter_(1, rows, torch.tensor([[.99, .01], [.01, .99]] * 2))
    torch.testing.assert_close(exact.mean(0), damaged.mean(0))
    torch.testing.assert_close(exact @ dictionary, damaged @ dictionary)
    assert measure.summarize(reference, measure.routed_probability(exact.log(), rows))["mean_tv"] == 0.
    assert measure.summarize(reference, measure.routed_probability(damaged.log(), rows))["mean_tv"] == pytest.approx(.49)
    permutation = torch.tensor([1, 0, 3, 2])
    torch.testing.assert_close(measure.routed_probability(damaged[:, permutation].log(), permutation[rows]),
                               measure.routed_probability(damaged.log(), rows))


def test_same_row_encoder_preserves_prior_odds_on_identifiable_local_pair():
    prob = measure.routed_probability(torch.tensor([[-.1, -.7]]), torch.tensor([[1, 1]]))
    assert prob.item() == 0.5
    means = torch.tensor([[[1., 0.], [-1., 0.]]])
    assert measure.likelihood_probability(torch.tensor([[1., 0.]]), means, .03).item() == 1.0


def evidence(tmp_path, *, error=0.01, ambiguous=200):
    gif = tmp_path / "goal.gif"
    gif.write_bytes(b"archived frames")
    source = "b" * 40
    api = "b" * 64
    batch = "c" * 64
    media_hash = adapter.file_hash(gif)
    scorer_hash = TASK["evaluation"]["sources"][adapter.SCORER]
    hashes = [f"{i:064x}" for i in measure.STEPS]
    rows = [{"step": step, "different_rows": dict(mean_tv=error, oracle_departure=.3, ambiguous_count=ambiguous),
            "same_row": dict(mean_tv=.05, oracle_departure=.05, ambiguous_count=200)} for step in measure.STEPS]
    curve = [adapter.flatten(row) for row in rows]
    report = dict(api_sha256=api, gif_sha256=media_hash, training_batch_sha256=batch, source_commit=source,
                  scorer_sha256=scorer_hash, sampling_law=adapter.POSTERIOR_PAIRS, pairs_per_arm=measure.PAIRS,
                  terminal_observations=rows[-5:], checkpoint_hashes=hashes)
    readout_hash = hashlib.sha256((json.dumps(report, indent=2, sort_keys=True) + "\n").encode()).hexdigest()
    return dict(pair_count=measure.PAIRS, scorer_sha256=scorer_hash, observations=curve, live=curve[-1],
                posterior_checkpoint_hashes=hashes, observation_checkpoints=[
                    {"step": n, "sha256": h} for n, h in zip(measure.STEPS, hashes)],
                posterior_readout=report, posterior_readout_sha256=readout_hash, api_receipt_sha256=api,
                original_api_receipt_sha256=api, batch_sequence_sha256=batch, source={"commit": source},
                actual_training_gif={"path": str(gif), "sha256": media_hash})


def test_forge_diagnostic_regrades_full_bound_evidence_and_checks_eligibility(tmp_path):
    assert adapter.grade(TASK, evidence(tmp_path))["status"] == "PASS"
    assert adapter.grade(TASK, evidence(tmp_path, error=.49))["status"] == "FAIL"
    assert adapter.grade(TASK, evidence(tmp_path, ambiguous=127))["status"] == "BLOCKED"
    data = evidence(tmp_path)
    data["observations"].pop(1)
    assert adapter.grade(TASK, data)["status"] == "INCOMPLETE"


def test_grade_rejects_impossible_same_row_error_and_detached_artifacts(tmp_path):
    data = evidence(tmp_path)
    data["observations"][4]["same_row_mean_tv"] = 0.011
    assert adapter.grade(TASK, data)["status"] == "INVALID"
    data = evidence(tmp_path)
    data["posterior_checkpoint_hashes"] = ["a" * 64] * 25
    assert adapter.grade(TASK, data)["status"] == "INVALID"
    data = evidence(tmp_path)
    data["observation_checkpoints"][6]["step"] = 42
    assert adapter.grade(TASK, data)["status"] == "INVALID"
    data = evidence(tmp_path)
    data["original_api_receipt_sha256"] = "d" * 64
    assert adapter.grade(TASK, data)["status"] == "INVALID"
    data = evidence(tmp_path)
    (tmp_path / "goal.gif").write_bytes(b"changed frames")
    assert adapter.grade(TASK, data)["status"] == "INVALID"


def test_byte_identical_media_can_be_graded_from_a_relocated_artifact_root(tmp_path):
    data = evidence(tmp_path)
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    (tmp_path / "goal.gif").rename(relocated / "goal.gif")
    assert adapter.grade(TASK, data)["status"] == "INCOMPLETE"
    data["artifact_root"] = str(relocated)
    assert adapter.grade(TASK, data)["status"] == "PASS"
    data["actual_training_gif"]["relative_path"] = "../goal.gif"
    assert adapter.grade(TASK, data)["status"] == "INVALID"


def test_frozen_catalog_loading_is_independent_of_checkout_bytes(tmp_path):
    from experiments.forge.views import read_task_catalog

    other = deepcopy(TASK)
    other["evaluation"]["sources"][adapter.SCORER] = "a" * 64
    config = tmp_path / "configs/forge/tasks"
    config.mkdir(parents=True)
    (config / "task.json").write_text(json.dumps(other))
    assert read_task_catalog(tmp_path)[adapter.TASK] == other
    assert adapter.preflight(other, {}, root=ROOT) == ["posterior odds source binding differs"]


def test_original_task_source_and_evidence_cannot_grade_the_new_probe():
    parent = adapter.training_task(TASK, ROOT)
    assert parent["id"] == "model_vae_categorical"
    assert adapter.grade(TASK, {"api_run_verdict": "PASS"})["status"] == "INCOMPLETE"
    for section, key, value in (("execution", "steps", 150), ("evaluation", "eval_samples", 100),
                                ("evaluation", "thresholds", parent["evaluation"]["thresholds"])):
        changed = deepcopy(TASK)
        changed[section][key] = value
        with pytest.raises(ValueError):
            adapter.training_task(changed, ROOT)
