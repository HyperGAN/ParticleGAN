"""Declarations for the paired-width finite response diagnostic."""
from pathlib import Path

from benchmarks.toy_audit.functional_trust_trajectory import (
    HORIZON,
    ID,
    IMPULSES,
    QUERIES,
    THRESHOLDS,
    WARMUP,
    WIDTHS,
)

from .api import task_formulation_context
from .contracts import file_hash
from .priors import prior_noise_sigma
from .sampling import FIXED_FEATURE_PANELS

RESOURCES = {"num_particles": 256, "z_dim": 4, "batch_size": 128}
PRIOR = {"kind": "mog", "sigma": 0.08, "standardize": False}
HOST = {"fixture": "fl_law4_narrow_trust_kreiss", "critic_widths": list(WIDTHS), "generator_width": 64,
        "steps_per_replica": HORIZON, "warmup_steps": WARMUP, "trainer_schedule": 600,
        "impulse_size": .001, "replicas": list(IMPULSES), "generator_bound": 3.,
        "strata": ["four_equal_common_modes", "rare_rail"], "resources": RESOURCES}
SOURCES = ["benchmarks/toy_audit/functional_trust_trajectory.py", "benchmarks/toy_audit/api_aligned_laws_45.py",
           "benchmarks/toy_audit/api_four_laws_4.py", "experiments/forge/functional_trust_trajectory.py",
           "experiments/forge/functional_trust_contract.py", "experiments/forge/functional_trust_grading.py",
           "experiments/forge/operator_parity.py", "lib/toy_models.py"]
COMPUTE = {"gpus": 0, "gpu_memory_mb": 0, "cpu_threads": 1, "allow_cpu": True, "timeout_seconds": 300}
GUARDS = {"finite_state": True, "optimizer_roles": ["generator", "discriminator", "prior"],
          "exact_optimizer_updates": True, "mechanism_exercised": True, "rng_isolation": True}


def validate_task(task, root=None):
    execution = {"host": ID, "host_definition": HOST, "host_source": "experiments/forge/functional_trust_trajectory.py",
                 "steps": WARMUP + HORIZON, "prior": PRIOR, "resources": RESOURCES, "prior_contract": "recipe_owned_v1",
                 "initializer": "deterministic_orthogonal", "execution_path": "public_trainer", "produces_state": False}
    evaluation = {"kind": ID, "observations": HORIZON, "eval_samples": QUERIES, "thresholds": THRESHOLDS,
                  "scoring_weights": "live", "eval_output_noise": "clean", "sampling_contract_version": 1,
                  "minimum_stable_checks": 1, "sampling_law": FIXED_FEATURE_PANELS, "guards": GUARDS}
    if task["id"] != ID or task["adapter"] != ID or task["resources"] != COMPUTE:
        raise ValueError("functional trust requires its paired CPU task contract")
    for section, fields in (("execution", execution), ("evaluation", evaluation)):
        for key, v in fields.items():
            if task[section].get(key) != v:
                raise ValueError(f"functional trust {section}.{key} differs from the protocol")
    hashes = task["evaluation"]["sources"]
    if set(hashes) != set(SOURCES) or root and any(file_hash(Path(root) / k) != v for k, v in hashes.items()):
        raise ValueError("functional trust source binding differs")


def context_for(request, task, device, root=None):
    validate_task(task, root)
    ctx = task_formulation_context(request["candidate"], task, request["protocol"], device=device, root=root)
    recipe = ctx.recipe
    if (ctx.device.type != "cpu" or request["protocol"]["seed"] != 0 or recipe.serve_average
            or (recipe.model, recipe.conditioning, recipe.encoder_mode, recipe.prior_code_law) != ("gan","scalar","none","table")
            or ctx.prior_config["kind"] != "mog" or ctx.prior_config["standardize"] or prior_noise_sigma(ctx.prior_config) != .08
            or any(getattr(recipe, k) != v for k, v in RESOURCES.items())):
        raise ValueError("functional trust requires CPU seed zero, live scalar GAN and fixed MoG capacity")
    return ctx


def preflight(task, candidate, *, root=None):
    try:
        context_for({"candidate": candidate, "protocol": {"seed": 0}}, task, "cpu", root)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        return [str(exc)]
    return []
