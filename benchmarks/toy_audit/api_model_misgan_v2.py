"""Public-API MisGAN v2: recipe-owned prior learning rate (no 0.02 host clamp).

Preserves ``benchmarks/toy_audit/api_model_misgan.py`` and legacy
``model_misgan_four_mode`` receipts byte-for-byte while declaring an explicit
v2 task cohort (``model_misgan_four_mode_v2``) that executes the candidate
recipe's own declared ``prior_lr_mult`` rather than overriding it to ``0.02``.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

import torch

from . import api_model_misgan as v1

VERSION = "misgan-four-mode-recipe-prior-lr-v2"
CHECKPOINT_VERSION = "misgan-four-mode-recipe-prior-lr-v2"
DEFAULT_RECIPE = v1.DEFAULT_RECIPE
CASE_ID = "api-model-misgan-four-mode-v2"
TASK_ID = "model_misgan_four_mode_v2"
RESOURCES = deepcopy(v1.RESOURCES)
CENTERS = v1.CENTERS
SIGMA = v1.SIGMA
BOUNDS = v1.BOUNDS
FROZEN_QUESTION = v1.FROZEN_QUESTION

FROZEN_HOST: dict[str, Any] = {
    **deepcopy(v1.FROZEN_HOST),
    "provider": "benchmarks.toy_audit.api_model_misgan_v2",
    "case_id": CASE_ID,
    "execution_contract": VERSION,
    "prior_lr_policy": "recipe_owned",
}


def _v1_compat_case(case: dict[str, Any]) -> dict[str, Any]:
    compat = deepcopy(case)
    compat["id"] = v1.CASE_ID
    compat["execution_contract"] = v1.VERSION
    compat["host_definition"] = deepcopy(v1.FROZEN_HOST)
    return compat


def list_cases() -> list[dict[str, Any]]:
    return [
        dict(
            id=CASE_ID,
            legacy_ids=[v1.CASE_ID, "pr196-block-recovery", "pr196-block-neural-imputer"],
            title="MisGAN v2: incomplete four-mode recovery and neural multimodal imputation (recipe-owned prior_lr_mult)",
            goal=FROZEN_QUESTION,
            kind="vector",
            default_steps=1200,
            batch_size=256,
            eval_samples=4096,
            default_recipe=DEFAULT_RECIPE,
            evaluation_observations=24,
            terminal_observations=5,
            protocol_seed=0,
            execution_contract=VERSION,
            prior_lr_policy="recipe_owned",
            thresholds=[list(x) for x in BOUNDS],
            forge_thresholds=[list(x) for x in BOUNDS],
            sampling=(
                "Clean live learned MoG64 R2 sigma=.025 -> learned affine 8D G_x; "
                "learned four-pattern categorical G_m. G_i neural logits on x*m,m sample "
                "a component and independent MoG noise through G_x; no component distances, "
                "ppost or oracle at inference. Executes the candidate recipe's declared prior_lr_mult."
            ),
            scope=(
                "Explicit v2 cohort of the four-corner Hadamard-8 incomplete-data MisGAN task: "
                "identical target, masks, architectures, and 12 numerical gates as model_misgan_four_mode, "
                "without Forge's legacy 0.02 prior_lr_mult host override."
            ),
            adaptation=(
                "Preserves legacy model_misgan_four_mode and benchmarks/toy_audit/api_model_misgan.py "
                "byte-for-byte; removes the host prior_lr_mult=0.02 ceiling so recipes own prior learning rate."
            ),
            host_definition=deepcopy(FROZEN_HOST),
            checkpoint_required=True,
            checkpoint_capabilities={"exact_continuation": True},
        )
    ]


def task_recipe(case: dict[str, Any], recipe_name: str | None = None, recipe=None):
    if case.get("execution_contract") != VERSION or case.get("host_definition") != FROZEN_HOST:
        raise ValueError("incompatible four-mode MisGAN v2 execution; use its declared v2 contract")
    return v1.task_recipe(_v1_compat_case(case), recipe_name=recipe_name, recipe=recipe)


def score(problem, generated, masks, predictions, ambiguous):
    return v1.score(problem, generated, masks, predictions, ambiguous)


class MisGANV2Fixture(v1.MisGANFixture):
    """Public-API MisGAN v2 fixture preserving exact v1 mathematics with recipe-owned prior_lr_mult."""

    def __init__(
        self,
        case: dict[str, Any],
        *,
        device: str = "cpu",
        seed: int = 0,
        recipe_name: str | None = None,
        max_steps: int | None = None,
        recipe=None,
    ) -> None:
        resolved = task_recipe(case, recipe_name=recipe_name, recipe=recipe)
        super().__init__(
            _v1_compat_case(case),
            device=device,
            seed=seed,
            max_steps=max_steps,
            recipe=resolved,
        )
        self.metadata = deepcopy(case)
        self.execution_contract = VERSION
        self.prior_lr_policy = "recipe_owned"

    @torch.no_grad()
    def observe(self, n: int = 4096, seed: int = 10000) -> dict[str, Any]:
        result = super().observe(n=n, seed=seed)
        result["observed_sampling"] = dict(
            contract=VERSION,
            prior_lr_policy="recipe_owned",
            prior_lr_mult=float(self.recipe.prior_lr_mult),
            scoring_weights="live",
            predictor="G.imputer neural categorical logits and G.data",
            posterior_resampling=False,
            sampling_law="uniform_MoG64_sigma_0.025",
            eval_output_noise="clean",
        )
        return result

    def state_dict(self) -> dict[str, Any]:
        saved = super().state_dict()
        saved["version"] = CHECKPOINT_VERSION
        saved["execution_contract"] = VERSION
        saved["prior_lr_policy"] = "recipe_owned"
        return saved

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("version") != CHECKPOINT_VERSION
            or state.get("execution_contract") != VERSION
            or state.get("prior_lr_policy") != "recipe_owned"
        ):
            raise ValueError("incompatible MisGAN v2 checkpoint; cannot substitute legacy or mismatched state")
        adapted = deepcopy(state)
        adapted["version"] = v1.CHECKPOINT_VERSION
        adapted["execution_contract"] = v1.VERSION
        adapted.pop("prior_lr_policy", None)
        super().load_state_dict(adapted)


def oracle_controls() -> dict[str, dict[str, Any]]:
    """Verify MisGAN v2 scorer passes a clairvoyant Bayes oracle and fails destructive controls."""
    with torch.random.fork_rng(devices=[]):
        problem = v1.Problem(device="cpu")
        rng = torch.Generator(device="cpu").manual_seed(919602)

        def _draw_complete(n: int) -> torch.Tensor:
            y = torch.randint(4, (n,), generator=rng)
            z = problem.centers[y] + SIGMA * torch.randn((n, 2), generator=rng)
            return problem.standardize(z @ problem.A.T)

        generated = _draw_complete(4096)
        masks = v1.sample_masks("block", 4096, rng, device="cpu")

        # Clairvoyant complete-data test predictions preserving observed entries
        z_pred = problem.centers[problem.y_test] + SIGMA * torch.randn((len(problem.y_test), 2), generator=rng)
        x_pred = problem.standardize(z_pred @ problem.A.T)
        predictions = problem.x_test * problem.m_test + x_pred * (1.0 - problem.m_test)

        # Clairvoyant ambiguous single-sensor posterior: equal 50/50 mass on modes 1 (-1,+1) and 2 (+1,-1)
        ax, amask = problem.ambiguous_queries()
        draws, n_q = 256, len(ax)
        branch = torch.where(torch.rand((draws, n_q), generator=rng) < 0.5, 1, 2)
        az = problem.centers[branch] + SIGMA * torch.randn((draws, n_q, 2), generator=rng)
        afull = problem.standardize(az @ problem.A.T)
        ambiguous = ax.unsqueeze(0) * amask.unsqueeze(0) + afull * (1.0 - amask.unsqueeze(0))

        out: dict[str, dict[str, Any]] = {}

        def _rec(name: str, res: dict[str, Any], expected: bool) -> None:
            out[name] = {
                "expected_pass": bool(expected),
                "passed": bool(res["passed"]),
                "failed_bounds": list(res["failed_bounds"]),
                "metrics": {
                    k: float(v) if isinstance(v, float) and math.isfinite(v) else v
                    for k, v in res["metrics"].items()
                },
            }

        # 1. Clairvoyant Bayes oracle MUST PASS all 12/12 bounds!
        _rec("misgan_v2_clairvoyant_oracle_pass", score(problem, generated, masks, predictions, ambiguous), True)

        # 2. Collapsed single-branch imputer on ambiguous queries MUST FAIL!
        az_collapse = problem.centers[torch.ones((draws, n_q), dtype=torch.long)] + SIGMA * torch.randn(
            (draws, n_q, 2), generator=rng
        )
        ambig_collapse = ax.unsqueeze(0) * amask.unsqueeze(0) + problem.standardize(
            az_collapse @ problem.A.T
        ) * (1.0 - amask.unsqueeze(0))
        _rec("misgan_v2_collapsed_imputer_fail", score(problem, generated, masks, predictions, ambig_collapse), False)

        # 3. Damaged imputer overwriting observed sensors MUST FAIL!
        bad_obs_pred = predictions + 0.25 * problem.m_test
        _rec("misgan_v2_overwritten_observed_fail", score(problem, generated, masks, bad_obs_pred, ambiguous), False)

        # 4. Off-plane 8D isotropic noise generator MUST FAIL!
        off_plane_gen = torch.randn((4096, 8), generator=rng)
        _rec("misgan_v2_off_plane_generator_fail", score(problem, off_plane_gen, masks, predictions, ambiguous), False)

        # 5. Degenerate constant mask generator MUST FAIL!
        bad_masks = problem.patterns[0].unsqueeze(0).expand(4096, 8).clone()
        _rec("misgan_v2_mask_collapse_fail", score(problem, generated, bad_masks, predictions, ambiguous), False)

        return out


def build_case(case_id: str, **kwargs) -> MisGANV2Fixture:
    if case_id != CASE_ID:
        raise ValueError(f"unknown MisGAN v2 case: {case_id!r}")
    return MisGANV2Fixture(list_cases()[0], **kwargs)
