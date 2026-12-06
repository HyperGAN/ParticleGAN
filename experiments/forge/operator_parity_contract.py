"""Frozen candidate-aware contract for matched residual Linear and Conv2d updates."""
from pathlib import Path

from .api import task_formulation_context
from .contracts import file_hash
from .priors import prior_noise_sigma
from .sampling import FIXED_FEATURE_PANELS

ID = "operator_parity_residual_rmsnorm_v1"
FIXTURE_ID = "fl_law4_cond_resbn_conv1x1_v3"
RESOURCES = {"num_particles": 512, "z_dim": 32, "batch_size": 256}
PRIOR = {"kind": "mog", "sigma": 0.1, "standardize": False}
HOST = {
    "fixture": FIXTURE_ID, "resources": RESOURCES, "model": "8 residual RMSNorm blocks of width 32",
    "operators": ["Linear", "Conv2d_1x1"], "target": "64-mode R32 Gaussian mixture, component sigma 0.08",
    "query_rng_seeds": {"prior_indices": 71001, "prior_noise": 71002, "target": 71003},
    "initial_max_abs_error": 1e-5, "reference_motion_floor": 1e-6,
}
THRESHOLDS = [
    ["max_relative_step_error", "<=", 0.05],
    ["generator_peak_rms_step", ">=", 1e-6],
    ["critic_peak_rms_step", ">=", 1e-6],
]
COMPUTE = {"gpus": 0, "gpu_memory_mb": 0, "cpu_threads": 1, "timeout_seconds": 120, "allow_cpu": True}
GUARDS = {"finite_state": True, "optimizer_roles": ["generator", "discriminator", "prior"],
          "exact_optimizer_updates": True, "mechanism_exercised": True, "rng_isolation": True}
SOURCES = {
    "experiments/forge/operator_parity.py", "experiments/forge/operator_parity_contract.py",
    "experiments/forge/operator_parity_grading.py", "benchmarks/toy_audit/operator_parity.py",
    "benchmarks/toy_audit/api_four_laws_4.py", "benchmarks/toy_audit/api_aligned_laws_45.py",
}


def validate_task(task, root=None):
    execution = task["execution"]
    evaluation = task["evaluation"]
    expected_execution = {"host": ID, "host_source": "experiments/forge/operator_parity.py", "steps": 8,
                          "host_definition": HOST, "resources": RESOURCES, "prior": PRIOR,
                          "initializer": "deterministic_orthogonal", "prior_contract": "recipe_owned_v1",
                          "execution_path": "public_trainer", "produces_state": False}
    expected_evaluation = {"kind": ID, "observations": 8, "minimum_stable_checks": 1, "eval_samples": 64,
                           "scoring_weights": "live", "sampling_contract_version": 1, "eval_output_noise": "clean",
                           "sampling_law": FIXED_FEATURE_PANELS, "thresholds": THRESHOLDS, "guards": GUARDS}
    if task.get("id") != ID or task.get("adapter") != "operator_parity":
        raise ValueError("operator parity task identity differs from the frozen host")
    if task.get("resources") != COMPUTE:
        raise ValueError("operator parity requires its single-threaded CPU cohort")
    for section, expected in ((execution, expected_execution), (evaluation, expected_evaluation)):
        for key, value in expected.items():
            if section.get(key) != value:
                raise ValueError(f"operator parity {key} differs from the frozen protocol")
    if set(evaluation["sources"]) != SOURCES:
        raise ValueError("operator parity source bindings differ")
    if root is not None:
        for path, digest in evaluation["sources"].items():
            if file_hash(Path(root) / path) != digest:
                raise ValueError(f"operator parity source differs: {path}")


def context_for(request, task, device, root=None):
    validate_task(task, root)
    protocol = request["protocol"]
    if type(protocol.get("seed")) is not int or protocol["seed"] != 0:
        raise ValueError("operator parity requires protocol seed 0")
    context = task_formulation_context(request["candidate"], task, protocol, device=device, root=root)
    recipe = context.recipe
    if (recipe.model, recipe.conditioning, recipe.encoder_mode, recipe.prior_code_law) != ("gan", "scalar", "none", "table"):
        raise ValueError("operator parity requires scalar unconditional GAN training with a table prior")
    if context.device.type != "cpu":
        raise ValueError("operator parity requires CPU execution")
    if recipe.serve_average or context.initializer != "deterministic_orthogonal":
        raise ValueError("operator parity requires live weights and the task initializer")
    if (context.prior_config.get("kind") != "mog" or context.prior_config.get("standardize") is not False
            or prior_noise_sigma(context.prior_config) != PRIOR["sigma"]
            or any(getattr(recipe, key) != value for key, value in RESOURCES.items())):
        raise ValueError("operator parity requires the frozen MoG and the declared twin dimensions")
    return context


def preflight(task, candidate, *, root=None):
    try:
        context_for({"candidate": candidate, "protocol": {"seed": 0}}, task, "cpu", root)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return [str(exc)]
    return []
