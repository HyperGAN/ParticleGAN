"""Five-word joint BiGAN hold v2 bound to five_word_joint_smoke_1800s.

Preserves byte-pinned legacy ``word_adapter.py`` / ``word_tasks.py`` and
``five_word_joint_hold.json`` while providing the calibrated 600s hold task
that continues ``five_word_joint_smoke_1800s``'s earliest confirmed passing
checkpoint for 4,000 updates with identical numerical bounds and every-check
retention grading.
"""
from __future__ import annotations

from pathlib import Path

from .api import CapabilityError, task_formulation_context
from .contracts import file_hash
from .priors import recipe_owned_prior
from .word_adapter import RESOURCES, THRESHOLDS
from .word_tasks import HOLD_KIND, HOLD_STEPS, HORIZON, OBSERVATIONS, grade as _word_tasks_grade, run_ladder

HOLD_V2_KIND = "word_hold_v2"
PARENT_TASK_ID = "five_word_joint_smoke_1800s"
EVALUATOR = "experiments.forge.word_hold_v2:grade"


def validate_task(task: dict, *, root: Path | None = None) -> None:
    """Validate the five_word_joint_hold_v2 contract against the frozen WordFixture."""
    from benchmarks.toy_audit.api_images import WORDS, WORD_CHARS, WORD_LENGTH, word_oracle_controls

    execution = task.get("execution")
    evaluation = task.get("evaluation")
    if task.get("adapter") != "word_joint" or not isinstance(execution, dict) or not isinstance(evaluation, dict):
        raise ValueError("word_hold_v2 requires adapter='word_joint' with execution and evaluation objects")
    if evaluation.get("kind") != HOLD_V2_KIND:
        raise ValueError(f"word_hold_v2 requires evaluation.kind == {HOLD_V2_KIND!r}")

    expected_host = {
        "words": list(WORDS),
        "characters": WORD_CHARS,
        "length": WORD_LENGTH,
        "generator_widths": [2, 64, 128, 168],
        "encoder_widths": [168, 128, 64, 2],
        "joint_critic_widths": [170, 256, 128, 1],
        "resources": RESOURCES,
    }
    if execution.get("host_definition") != expected_host:
        raise ValueError("word_hold_v2 host definition differs from the shared retained fixture")
    if execution.get("execution_path") != "public_components":
        raise ValueError("word_hold_v2 requires its explicit public_components execution path")
    if execution.get("original_schedule_horizon") != HORIZON:
        raise ValueError("word_hold_v2 preserves the original 20,000-update schedule horizon")
    if (
        execution.get("steps") != HOLD_STEPS
        or execution.get("produces_state") is not False
        or execution.get("continuation_of") != PARENT_TASK_ID
        or task.get("dependencies") != [{"task": PARENT_TASK_ID, "kind": "checkpoint"}]
    ):
        raise ValueError(
            f"word_hold_v2 continues {PARENT_TASK_ID} for exactly {HOLD_STEPS} updates with produces_state=false"
        )

    if not recipe_owned_prior(task):
        raise ValueError("word_hold_v2 requires prior_contract='recipe_owned_v1'")
    prior = execution.get("prior", {})
    expected_prior = {"kind": "particle_cloud", "sigma": 0.0, "standardize": False}
    if any(prior.get(k) != v for k, v in expected_prior.items()) or "learnable" in prior:
        raise ValueError("word_hold_v2 requires its explicit five-row recipe-owned particle-cloud exception")
    if not isinstance(prior.get("exception_reason"), str) or not prior["exception_reason"].strip():
        raise ValueError("finite-word particle-cloud exception needs its reason")

    fixed = {
        "thresholds": THRESHOLDS,
        "eval_samples": 1024,
        "observations": OBSERVATIONS,
        "scoring_weights": "live",
        "evaluator": EVALUATOR,
        "confirmation": "independent_draw_same_state",
        "hold_policy": "all_scheduled_checks_including_restored_state",
    }
    if any(evaluation.get(k) != v for k, v in fixed.items()):
        raise ValueError("word_hold_v2 requires unchanged full bounds, 24 paired checks, and strict hold policy")

    for name, control in word_oracle_controls().items():
        if control["passed"] != control["expected_pass"]:
            raise ValueError(f"word scorer control failed: {name}")

    if root is not None:
        for rel_path, expected_hash in evaluation.get("sources", {}).items():
            if file_hash(Path(root) / rel_path) != expected_hash:
                raise ValueError(f"word_hold_v2 source binding differs: {rel_path}")


def word_hold_v2_context(request: dict, task: dict, device: str, *, root: Path | None = None):
    validate_task(task, root=root)
    context = task_formulation_context(
        request["candidate"], task, request.get("protocol"), device=device, root=root
    )
    if context.initializer != "deterministic_orthogonal":
        raise CapabilityError(["joint word host requires named deterministic orthogonal initialization"])
    if (
        context.recipe.model != "gan"
        or context.recipe.conditioning != "scalar"
        or context.recipe.encoder_mode != "none"
    ):
        raise CapabilityError(
            ["joint word fixture binds its own encoder and joint adversarial objective; recipe objective incompatible"]
        )
    return context


def preflight(task: dict, candidate: dict, *, root: Path | None = None) -> list[str]:
    try:
        word_hold_v2_context({"candidate": candidate, "protocol": {"seed": 0}}, task, "cpu", root=root)
    except (ValueError, KeyError, TypeError, OSError) as error:
        return error.blockers if isinstance(error, CapabilityError) else [str(error)]
    return []


def run_word_hold_v2(
    request: dict,
    task: dict,
    output: Path,
    device: str,
    *,
    execution_limit: int | None = None,
    capture_media: bool = False,
    prerequisites: dict | None = None,
    retain_scored_outputs: bool = True,
):
    """Execute five_word_joint_hold_v2 through the shared WordFixture ladder."""
    context = word_hold_v2_context(request, task, device)
    delegated = {
        **task,
        "evaluation": {**task["evaluation"], "kind": HOLD_KIND},
    }
    return run_ladder(
        request,
        delegated,
        output,
        device,
        context=context,
        execution_limit=execution_limit,
        capture_media=capture_media,
        prerequisites=prerequisites,
        retain_scored_outputs=retain_scored_outputs,
    )


def grade(task: dict, evidence: dict) -> dict:
    """Validate the v2 hold contract and grade all 25 restored + scheduled checks."""
    validate_task(task)
    delegated = {
        **task,
        "execution": {**task["execution"], "continuation_of": "five_word_joint_smoke"},
        "evaluation": {
            **task["evaluation"],
            "kind": HOLD_KIND,
            "evaluator": "experiments.forge.word_tasks:grade",
        },
        "dependencies": [{"task": "five_word_joint_smoke", "kind": "checkpoint"}],
    }
    return _word_tasks_grade(delegated, evidence)
