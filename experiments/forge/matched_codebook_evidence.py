"""Cross-check the terminal paired codebook measurements against their atom counts."""
import math
import re

import torch

from benchmarks.toy_audit.api_four_laws_123 import noisy_codebook_parameters

from .api import TRAINER_STREAM_BINDINGS
from .state import state_digest


def _digests(row, expected_keys):
    return (isinstance(row, dict) and row.keys() == set(expected_keys)
            and all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in row.values()))


def _terminal_metrics(atoms, count, live):
    weights, centers, _, _ = noisy_codebook_parameters()
    if atoms.get("target_weights") != weights.tolist() or atoms.get("centers") != centers.tolist():
        raise ValueError("terminal codebook centers or weights differ from the frozen target")
    mass, captured, derived = {}, {}, {}
    for arm in ("zero", "jitter"):
        row = atoms[arm]
        counts, near = row["counts"], row["near_counts"]
        for values in (counts, near):
            if (not isinstance(values, list) or len(values) != len(weights)
                    or any(type(n) is not int or not 0 <= n <= count for n in values)):
                raise ValueError(f"invalid {arm} atom counts")
        if sum(counts) > count or any(n > c for n, c in zip(near, counts)):
            raise ValueError(f"contradictory {arm} near/total counts")
        mass[arm] = torch.tensor(counts, dtype=torch.float32) / count
        captured[arm] = torch.tensor(near) >= (0.25 * weights * count).clamp_min(2)
        err = mass[arm] - weights
        for name, expected, kind in (("captured", captured[arm], bool),
                                     ("mass", mass[arm], float), ("mass_error", err, float)):
            values = row[name]
            if (not isinstance(values, list) or any(type(v) is not kind for v in values)
                    or values != expected.tolist()):
                raise ValueError(f"{arm} {name} differs from atom counts")
        derived[f"{arm}_finite_fraction"] = sum(counts) / count
        derived[f"{arm}_atom_recall"] = float(captured[arm].float().mean())
        derived[f"{arm}_mass_tv"] = float(0.5 * err.abs().sum())
        # Distances within individual cells cannot be reconstructed from counts.
        # Every sample beyond the capture radius also exceeds the smaller outlier radius.
        outlier, rms = live[f"{arm}_outlier_rate"], live[f"{arm}_rms_nearest_dist"]
        if not (type(outlier) in (float, int) and (count - sum(near)) / count <= outlier <= 1
                and type(rms) in (float, int) and math.isfinite(rms) and rms >= 0):
            raise ValueError(f"invalid {arm} terminal distance measurements")
    derived["shared_atom_recall"] = float((captured["zero"] & captured["jitter"]).float().mean())
    derived["cross_endpoint_mass_tv"] = float(0.5 * (mass["zero"] - mass["jitter"]).abs().sum())
    derived["max_mass_tv"] = max(derived["zero_mass_tv"], derived["jitter_mass_tv"])
    derived["min_finite_fraction"] = min(derived["zero_finite_fraction"], derived["jitter_finite_fraction"])
    for name in ("rms_nearest_dist", "outlier_rate"):
        derived[f"max_{name}"] = max(live[f"zero_{name}"], live[f"jitter_{name}"])
    if any(type(live[name]) not in (float, int) or live[name] != value for name, value in derived.items()):
        raise ValueError("terminal codebook metrics disagree with recorded per-atom measurements")


def check_endpoints(task, evidence):
    row = evidence.get("endpoints")
    if not isinstance(row, dict):
        return "INCOMPLETE", "missing terminal codebook endpoints"
    count = task["evaluation"]["eval_samples"]
    try:
        if (row["step"] != task["execution"]["steps"] or row["eval_samples_per_arm"] != count
                or row["jitter_ratios"] != task["execution"]["host_definition"]["jitter_ratios"]):
            raise ValueError("terminal codebook step, sample count, or jitter endpoints differ")
        batch = row["batch_sha256"]
        if (not _digests(batch, ("labels", "zero", "jitter")) or len(set(batch.values())) != 3
                or state_digest(batch) != evidence["batch_sequence_sha256"]):
            raise ValueError("terminal codebook batch sequence digests disagree")
        streams = row["trainer_streams_sha256"]
        if (not isinstance(streams, dict) or streams.keys() != {"zero", "jitter"}
                or not _digests(streams["zero"], TRAINER_STREAM_BINDINGS) or streams["zero"] != streams["jitter"]):
            raise ValueError("terminal codebook trainer streams differ or are incomplete")
        _terminal_metrics(row["atoms"], count, evidence["live"])
    except KeyError as error:
        return "INCOMPLETE", f"missing terminal codebook evidence {error}"
    except (ValueError, TypeError, AttributeError) as error:
        return "INVALID", str(error)
    return None
