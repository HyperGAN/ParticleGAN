"""Empirical train-split Bayes sanity controls alongside ``oracle`` for particlegan_forge.

A ``val``-verbatim ``oracle`` can score ``0.0`` on a divergence metric even when the
finite-sample ``train``-vs-``val`` empirical Bayes floor is far above the declared
task threshold (for example, ``0.497`` vs ``<= 0.25``).  ``EmpiricalBaselineSpec``,
``check_empirical_baseline``, and ``validate_task_controls`` provide opt-in contract,
runner, and reporting support to surface impossible or overly tight thresholds before
training compute is spent, while staying 100% backward compatible for suites that do
not configure empirical baselines.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

from .contracts import finite_number, has_nonfinite, identifier, json_safe

EMPIRICAL_BASELINE_STATUSES = frozenset({"PASS", "WARN", "FAIL", "UNMEASURED"})


@dataclass
class EmpiricalBaselineSpec:
    """Opt-in empirical train-split Bayes sanity control declaration for a ``TaskSpec``.

    Attributes:
        name: Identifier for the empirical baseline (default ``"empirical_train_split"``).
        description: Human-readable explanation of the train-split estimator/protocol.
        metrics: Optional pre-measured train-vs-val metric values for static contract
            auditing and report rendering (e.g., ``{"midi_bigram_js": 0.497}``).
        tight_margin_ratio: Minimum relative headroom ``margin / max(|bound|, |val|)``
            below which a passing bound is flagged ``"TIGHT"`` (default ``0.05``;
            set ``0.0`` to disable tightness warnings).
        strict: If ``True``, failing any task threshold raises an error during
            ``ForgeWorkspace.validate()`` and ``validate_task_controls()``.
    """

    name: str = "empirical_train_split"
    description: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    tight_margin_ratio: float = 0.05
    strict: bool = False

    def __post_init__(self) -> None:
        identifier(self.name, "empirical baseline name")
        if not isinstance(self.description, str):
            raise ValueError("empirical baseline description must be a string")
        if not isinstance(self.metrics, Mapping):
            raise ValueError("empirical baseline metrics must be a mapping")
        cleaned: dict[str, float] = {}
        for k, v in self.metrics.items():
            identifier(k, "empirical baseline metric")
            cleaned[k] = finite_number(v, f"empirical baseline metric {k!r}")
        self.metrics = cleaned
        ratio = finite_number(self.tight_margin_ratio, "tight_margin_ratio")
        if ratio < 0.0:
            raise ValueError("tight_margin_ratio must be >= 0")
        self.tight_margin_ratio = ratio
        if not isinstance(self.strict, bool):
            raise ValueError("empirical baseline strict must be a bool")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "tight_margin_ratio": float(self.tight_margin_ratio),
            "strict": bool(self.strict),
        }
        if self.description:
            out["description"] = self.description
        if self.metrics:
            out["metrics"] = {k: float(v) for k, v in sorted(self.metrics.items())}
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EmpiricalBaselineSpec:
        if not isinstance(data, Mapping):
            raise ValueError("empirical_baseline must be a mapping")
        return cls(
            name=str(data.get("name", "empirical_train_split")),
            description=str(data.get("description", "")),
            metrics=dict(data.get("metrics", {})),
            tight_margin_ratio=float(data.get("tight_margin_ratio", 0.05)),
            strict=bool(data.get("strict", False)),
        )


def _signed_margin(op: str, value: float, bound: float) -> float:
    if op in ("<=", "<"):
        return float(bound) - float(value)
    if op in (">=", ">"):
        return float(value) - float(bound)
    return -abs(float(value) - float(bound))


def check_empirical_baseline(
    task: Any,
    metrics: Mapping[str, Any] | None = None,
    *,
    baseline_name: str | None = None,
    tight_margin_ratio: float | None = None,
    strict: bool | None = None,
) -> dict[str, Any]:
    """Compare empirical train-split metrics against ``task.thresholds``.

    Returns a structured diagnostic report with ``status`` in
    ``{"PASS", "WARN", "FAIL", "UNMEASURED"}``:
      - ``"FAIL"``: empirical train-split baseline violates one or more thresholds
        (``impossible_bounds``), exposing thresholds set past the finite-sample floor.
      - ``"WARN"``: all measured bounds pass, but one or more are within
        ``tight_margin_ratio`` of the empirical floor (``tight_bounds``).
      - ``"PASS"``: at least one threshold metric was measured and all pass with headroom.
      - ``"UNMEASURED"``: none of the task's threshold metrics were present.
    """
    spec: EmpiricalBaselineSpec | None = getattr(task, "empirical_baseline", None)
    eff_name = baseline_name or (spec.name if spec is not None else "empirical_train_split")
    eff_ratio = (
        float(tight_margin_ratio)
        if tight_margin_ratio is not None
        else (float(spec.tight_margin_ratio) if spec is not None else 0.05)
    )
    if isinstance(eff_ratio, bool) or not math.isfinite(eff_ratio) or eff_ratio < 0.0:
        raise ValueError("tight_margin_ratio must be a finite number >= 0")
    eff_strict = (
        bool(strict)
        if strict is not None
        else (bool(spec.strict) if spec is not None else False)
    )
    source_metrics: Mapping[str, Any] = (
        metrics if metrics is not None else (spec.metrics if spec is not None else {})
    )

    bound_checks: list[dict[str, Any]] = []
    impossible_bounds: list[str] = []
    tight_bounds: list[str] = []
    warnings: list[str] = []
    measured_count = 0

    for b in task.thresholds:
        expr = f"{b.metric} {b.op} {b.bound}"
        if b.metric not in source_metrics:
            bound_checks.append(
                {
                    "metric": b.metric,
                    "op": b.op,
                    "bound": float(b.bound),
                    "empirical": None,
                    "passed": None,
                    "margin": None,
                    "relative_margin": None,
                    "status": "UNMEASURED",
                }
            )
            continue

        measured_count += 1
        raw_val = source_metrics[b.metric]
        is_finite = (
            not isinstance(raw_val, bool)
            and isinstance(raw_val, (int, float))
            and math.isfinite(float(raw_val))
        )
        if not is_finite:
            detail = f"{expr} (empirical={raw_val!r}, non-finite)"
            impossible_bounds.append(detail)
            warnings.append(
                f"{task.id}: empirical baseline {eff_name!r} produced non-finite value for {detail}"
            )
            bound_checks.append(
                {
                    "metric": b.metric,
                    "op": b.op,
                    "bound": float(b.bound),
                    "empirical": None,
                    "passed": False,
                    "margin": None,
                    "relative_margin": None,
                    "status": "IMPOSSIBLE",
                }
            )
            continue

        val = float(raw_val)
        passed = b.check(val)
        margin = _signed_margin(b.op, val, float(b.bound))
        scale = max(abs(float(b.bound)), abs(val), 1e-12)
        rel_margin = 0.0 if (val == 0.0 and float(b.bound) == 0.0) else (margin / scale)

        if not passed:
            b_status = "IMPOSSIBLE"
            detail = f"{expr} (empirical={val:.6g}, margin={margin:+.6g})"
            impossible_bounds.append(detail)
            warnings.append(
                f"{task.id}: threshold {expr} violates empirical train-split floor "
                f"{eff_name!r} (empirical={val:.6g}, margin={margin:+.6g})"
            )
        elif (
            b.op != "=="
            and not (val == 0.0 and float(b.bound) == 0.0)
            and eff_ratio > 0.0
            and rel_margin < eff_ratio
        ):
            b_status = "TIGHT"
            detail = f"{expr} (empirical={val:.6g}, margin={margin:+.6g}, rel={rel_margin:.3f} < {eff_ratio:.3f})"
            tight_bounds.append(detail)
            warnings.append(
                f"{task.id}: threshold {expr} is tight against empirical train-split floor "
                f"{eff_name!r} (empirical={val:.6g}, headroom={rel_margin:.1%} < {eff_ratio:.1%})"
            )
        else:
            b_status = "OK"

        bound_checks.append(
            {
                "metric": b.metric,
                "op": b.op,
                "bound": float(b.bound),
                "empirical": val,
                "passed": passed,
                "margin": margin,
                "relative_margin": rel_margin,
                "status": b_status,
            }
        )

    if measured_count == 0:
        status = "UNMEASURED"
    elif impossible_bounds:
        status = "FAIL"
    elif tight_bounds:
        status = "WARN"
    else:
        status = "PASS"

    return json_safe(
        {
            "task_id": task.id,
            "baseline_name": eff_name,
            "status": status,
            "strict": eff_strict,
            "tight_margin_ratio": eff_ratio,
            "measured_bounds": measured_count,
            "total_bounds": len(task.thresholds),
            "impossible_bounds": impossible_bounds,
            "tight_bounds": tight_bounds,
            "warnings": warnings,
            "metrics": dict(source_metrics),
            "bounds": bound_checks,
        }
    )


def _grade_control_metrics(task: Any, metrics: Mapping[str, Any]) -> dict[str, Any]:
    from .tiers import grade_sustained_observations

    obs_steps = task.observation_steps()[-task.minimum_stable_checks :]
    obs = [{"step": int(s), "metrics": dict(metrics)} for s in obs_steps]
    grade = grade_sustained_observations(
        task,
        obs,
        all_finite=not has_nonfinite(metrics),
        unintended_rng_deviations=0,
        completed_steps=task.steps,
    )
    return {
        "verdict": grade["status"],
        "metrics": json_safe(dict(metrics)),
        "failed_bounds": list(grade.get("failed_bounds", [])),
    }


def validate_task_controls(
    task: Any,
    *,
    oracle_metrics: Mapping[str, Any] | None = None,
    empirical_metrics: Mapping[str, Any] | None = None,
    destructive_metrics: Mapping[str, Mapping[str, Any]] | None = None,
    empirical_name: str | None = None,
    tight_margin_ratio: float | None = None,
    strict_empirical: bool | None = None,
    raise_on_failure: bool = True,
) -> dict[str, Any]:
    """Validate ``oracle``, destructive controls, and optional empirical train-split baseline.

    Detects the ``lm_forge`` pathology where a ``val``-verbatim ``oracle`` scores ``PASS``
    (e.g., ``0.0``) while the non-cheating empirical train-split baseline fails a task
    threshold (setting ``masked_by_oracle=True`` and surfacing explicit warnings/errors).
    """
    violations: list[str] = []
    warnings: list[str] = []

    oracle_out: dict[str, Any] | None = None
    if oracle_metrics is not None:
        oracle_out = _grade_control_metrics(task, oracle_metrics)
        if oracle_out["verdict"] != "PASS":
            violations.append(
                f"{task.id}: oracle did not PASS ({oracle_out['verdict']}: "
                f"{oracle_out['failed_bounds']}, metrics={oracle_out['metrics']})"
            )

    destructive_out: dict[str, dict[str, Any]] = {}
    if destructive_metrics is not None:
        for name, metrics in destructive_metrics.items():
            graded = _grade_control_metrics(task, metrics)
            destructive_out[str(name)] = graded
            if graded["verdict"] != "FAIL":
                violations.append(
                    f"{task.id}: destructive control {name!r} did not FAIL "
                    f"(got {graded['verdict']}, metrics={graded['metrics']})"
                )

    spec: EmpiricalBaselineSpec | None = getattr(task, "empirical_baseline", None)
    eff_strict = (
        bool(strict_empirical)
        if strict_empirical is not None
        else (bool(spec.strict) if spec is not None else False)
    )
    empirical_out: dict[str, Any] | None = None
    has_empirical = empirical_metrics is not None or (spec is not None and bool(spec.metrics))
    if has_empirical:
        empirical_out = check_empirical_baseline(
            task,
            empirical_metrics,
            baseline_name=empirical_name,
            tight_margin_ratio=tight_margin_ratio,
            strict=eff_strict,
        )
        warnings.extend(empirical_out["warnings"])

    masked_by_oracle = bool(
        oracle_out is not None
        and oracle_out["verdict"] == "PASS"
        and empirical_out is not None
        and empirical_out["status"] == "FAIL"
    )
    if masked_by_oracle:
        warnings.append(
            f"{task.id}: oracle passed while empirical train-split baseline "
            f"{empirical_out['baseline_name']!r} failed "
            f"({'; '.join(empirical_out['impossible_bounds'])}); "
            "threshold may be impossible relative to the finite-sample Bayes floor"
        )

    if empirical_out is not None and empirical_out["status"] == "FAIL" and eff_strict:
        violations.append(
            f"{task.id}: empirical train-split baseline {empirical_out['baseline_name']!r} "
            f"failed thresholds: {'; '.join(empirical_out['impossible_bounds'])}"
        )

    if violations:
        status = "FAIL"
    elif empirical_out is not None and empirical_out["status"] in {"FAIL", "WARN"}:
        status = "WARN"
    elif oracle_out is None and not destructive_out and (empirical_out is None or empirical_out["status"] == "UNMEASURED"):
        status = "UNMEASURED"
    else:
        status = "PASS"

    report = json_safe(
        {
            "task_id": task.id,
            "status": status,
            "oracle": oracle_out,
            "empirical_baseline": empirical_out,
            "destructive": destructive_out,
            "masked_by_oracle": masked_by_oracle,
            "warnings": warnings,
            "violations": violations,
        }
    )
    if violations and raise_on_failure:
        raise RuntimeError(
            "particlegan_forge control verification failed:\n  - " + "\n  - ".join(violations)
        )
    return report
