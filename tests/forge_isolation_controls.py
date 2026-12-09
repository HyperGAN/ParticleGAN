"""Check live capability attribution against a concrete scorer counterexample."""
import json
from pathlib import Path


CONFIGS = Path(__file__).resolve().parents[1] / "configs/forge"


def require_contextual_if_accepted(task_id: str, capability: str, accepted: bool) -> None:
    """An accepted shortcut prevents isolation until the scorer can reject it."""
    if accepted:
        sidecar = json.loads((CONFIGS / "task-documentation" / f"{task_id}.json").read_text())
        task = json.loads((CONFIGS / "tasks" / f"{task_id}.json").read_text())
        capabilities = {**sidecar, **task.get("documentation", {})}["capabilities"]
        assert capability in capabilities["exercises"] and capability not in capabilities["isolates"], (
            f"{task_id} accepts the damaged control for {capability}"
        )
