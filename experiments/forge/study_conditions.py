"""Check the declared assumptions of a study against its frozen tasks and final metrics."""
from __future__ import annotations

import math

from .contracts import METRIC_COMPARATORS, identifier


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _scalar(value):
    return isinstance(value, (str, bool)) or _number(value)


def validate(conditions):
    if not isinstance(conditions, list) or not conditions:
        raise ValueError("conditions_of_applicability must be a nonempty list")
    for condition in conditions:
        if not isinstance(condition, dict) or "task_id" not in condition:
            raise ValueError("each condition of applicability must name its task")
        identifier(condition.get("task_id"), "condition task")
        if not isinstance(condition.get("assumption"), str) or not condition["assumption"].strip():
            raise ValueError("condition requires a stated assumption")
        fields = condition.keys() - {"assumption", "task_id"}
        if fields == {"task_field", "equals"}:
            path = condition["task_field"]
            if (not isinstance(path, list) or len(path) < 2
                    or not all(isinstance(k, str) and k.strip() for k in path)
                    or path[0] not in ("execution", "evaluation") or not _scalar(condition["equals"])):
                raise ValueError("condition task_field needs an execution/evaluation path and scalar equals")
        elif fields == {"final_metric", "op", "threshold"}:
            if (not isinstance(condition["final_metric"], str) or not condition["final_metric"].strip()
                    or not isinstance(condition["op"], str) or condition["op"] not in METRIC_COMPARATORS
                    or not _number(condition["threshold"])):
                raise ValueError("condition final_metric needs a metric name, comparator and finite threshold")
        else:
            raise ValueError("condition must specify exactly one task_field or final_metric check")


def check(conditions, tasks, rows_by_task):
    """Use only the frozen task declaration and an independently graded numerical row."""
    results = []
    for condition in conditions:
        task_id = condition["task_id"]
        met = None
        if "task_field" in condition:
            value = tasks.get(task_id)
            for key in condition["task_field"]:
                value = value.get(key) if isinstance(value, dict) else None
            if _scalar(value):
                expected = condition["equals"]
                # JSON booleans are distinct from numbers (Python's True == 1).
                met = (type(value) is bool) == (type(expected) is bool) and value == expected
        else:
            row = rows_by_task.get(task_id, {})
            metrics = row.get("metrics")
            value = None
            if row.get("gate_status") in ("PASS", "FAIL") and isinstance(metrics, dict):
                value = metrics.get(condition["final_metric"])
            if _number(value):
                met = METRIC_COMPARATORS[condition["op"]](value, condition["threshold"])
        status = "unmeasured" if met is None else ("met" if met else "not_met")
        results.append({**condition, "value": value if met is not None else None, "status": status})
    return results
