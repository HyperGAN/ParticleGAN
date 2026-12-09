"""Regrade compact terminal atom witnesses with no trainer or run directory."""
import hashlib
from copy import deepcopy

import pytest
import torch

from benchmarks.toy_audit import api_matched_codebook as provider
from experiments.forge.api import TRAINER_STREAM_BINDINGS
from experiments.forge.matched_codebook_evidence import check_endpoints
from experiments.forge.state import state_digest


@pytest.fixture(scope="module")
def measured():
    spec = provider.SPEC
    count = spec["eval_samples"]
    task = {"execution": {"steps": spec["steps"], "host_definition": spec}, "evaluation": {"eval_samples": count}}
    zero, jitter, labels = provider.paired_draw(count, torch.Generator().manual_seed(27310))
    # A measured, incomplete target recovery should retain its numerical verdict.
    jitter[labels == 0] = jitter[0].clone()
    jitter[0] = float("nan")
    result, atoms = provider.score_pair(zero, jitter, (zero, jitter))
    batch = {name: hashlib.sha256(t.numpy().tobytes()).hexdigest() for name, t in
             (("zero", zero), ("jitter", jitter), ("labels", labels))}
    streams = {name: hashlib.sha256(name.encode()).hexdigest() for name in TRAINER_STREAM_BINDINGS}
    endpoints = {"step": spec["steps"], "eval_samples_per_arm": count, "jitter_ratios": spec["jitter_ratios"],
                 "atoms": atoms, "batch_sha256": batch, "trainer_streams_sha256": {"zero": streams, "jitter": streams.copy()}}
    return task, {"endpoints": endpoints, "batch_sequence_sha256": state_digest(batch), "live": result["metrics"]}


def test_accepts_complete_terminal_witness_even_when_an_endpoint_fails(measured):
    task, evidence = measured
    assert evidence["live"]["min_finite_fraction"] < 1
    assert check_endpoints(task, evidence) is None


@pytest.mark.parametrize("tamper", ["counts", "subset", "captured", "mass", "geometry", "summary", "stream", "batch", "missing"])
def test_rejects_inconsistent_endpoint_witness(measured, tamper):
    task, evidence = deepcopy(measured)
    endpoint = evidence["endpoints"]
    jitter = endpoint["atoms"]["jitter"]
    if tamper == "counts":
        jitter["counts"][2] += 1
    elif tamper == "subset":
        jitter["near_counts"][2] = jitter["counts"][2] + 1
    elif tamper == "captured":
        jitter["captured"][2] = not jitter["captured"][2]
    elif tamper == "mass":
        jitter["mass_error"][2] += 0.1
    elif tamper == "geometry":
        endpoint["atoms"]["centers"].reverse()
    elif tamper == "summary":
        evidence["live"]["cross_endpoint_mass_tv"] = 0.7
    elif tamper == "stream":
        endpoint["trainer_streams_sha256"]["jitter"].pop("latent_generator")
    elif tamper == "batch":
        endpoint["batch_sha256"]["jitter"] = endpoint["batch_sha256"]["zero"]
    else:
        del jitter["counts"]
    assert check_endpoints(task, evidence)[0] == ("INCOMPLETE" if tamper == "missing" else "INVALID")
