"""Passing counterexamples to capability attribution under the reviewed task gates.

If a scorer accepts a damaged fixture, its sidecar must describe that
capability as contextual. A stronger scorer may reject the same fixture.
"""
import math

import pytest
import torch

from benchmarks.toy_audit import api_aligned_laws_123 as aligned
from benchmarks.toy_audit import api_bytegan as bytegan
from tests.forge_isolation_controls import require_contextual_if_accepted


def test_bytegan_input_reconstruction_can_bypass_every_particle_pair():
    x = bytegan.BYTE_CORNERS
    encoded = -2 * x

    def decode(z):
        return torch.where(z.abs() > 1.5, -0.5 * z, z)

    observation = bytegan.score_bytegan_bigan_dictionary(x, decode(x), encoded, decode(encoded))
    assert observation["metrics"]["encoder_cycle_match_bytes"] == 0
    require_contextual_if_accepted(
        "bytegan_bigan_dictionary", "invert_bidirectional_encoder_fibers", observation["passed"],
    )


def test_chart_shuffled_chord_interiors_pass_all_geometry_gates():
    angles = torch.linspace(0, aligned._ARC_SPAN, 12)

    def arc(a):
        return aligned._ARC_RADIUS * torch.stack((a.cos(), a.sin()), dim=-1)

    fractions = torch.tensor([0.25, 0.5, 0.75])
    mids = angles[:-1, None] + fractions * torch.diff(angles)[:, None]
    # Send every chord's interior to a distant chord on the same sheet.
    wrong = arc(mids.roll(5, dims=0))
    assert (wrong - arc(mids)).norm(dim=-1).min() > aligned._ARC_RADIUS
    rng = torch.Generator().manual_seed(0)
    hex_samples = aligned.sample_hex16_target(1024, rng)
    xy = 2 * torch.rand(256, 2, generator=rng) - 1
    saddle = torch.column_stack((xy, aligned.saddle_height(xy[:, 0], xy[:, 1])))
    score = aligned.score_fl_law1_chart_smooth_and_atomic(
        arc(angles), interp_samples=wrong.flatten(0, 1),
        noisy_samples=hex_samples, saddle_bary_samples=saddle,
    )
    require_contextual_if_accepted(
        "fl_law1_chart_smooth_and_atomic", "interpolate_smooth_curved_manifold", score["passed"],
    )


def test_mixed_derivative_direction_accepts_a_hundredfold_gain_error():
    # Positive rescaling of the penalty changes the gradient magnitude at every
    # parameter, while the FP32 mixed-derivative direction stays identical.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        disc = aligned.SmoothResNetGroupNormViTCritic(
            in_ch=3, base_ch=16, vit_dim=32, vit_heads=4,
        )
    rng = torch.Generator().manual_seed(0)
    real = aligned.sample_sprites_target(4, rng)
    fake = aligned.sample_sprites_target(4, rng)

    def scaled_penalty(d, x, y):
        norms = []
        for inputs in (x, y):
            inputs = inputs.detach().requires_grad_(True)
            grad, = torch.autograd.grad(d(inputs).sum(), inputs, create_graph=True)
            norms.append(grad.flatten(1).square().sum(dim=1).mean())
        return 100 * 0.5 * sum(norms)

    # The penalty is deterministic, so additional probe averages are identical.
    cos = aligned._penalty_grad_cos_ror_probe(disc, scaled_penalty, real, fake, seed=0, num_probes=1)
    observation = aligned.score_fl_law2_deriv_smooth_vit(
        fake, critic_obs=aligned._public_critic_observables(disc, real, fake),
        penalty_grad_cos_ror=cos, reference=real,
    )
    require_contextual_if_accepted(
        "fl_law2_deriv_smooth_vit", "preserve_mixed_derivative_faithfulness", observation["passed"],
    )


def test_masked_observation_centroids_pass_without_any_within_mode_variance():
    geom = aligned._obs8_geom()
    points = geom["centers_2d"].repeat(256, 1) @ geom["A"].T
    assert points.unique(dim=0).shape[0] == 4
    observation = aligned.score_fl_law3_obs_indep_mask_v2(points)
    require_contextual_if_accepted(
        "fl_law3_obs_indep_mask_v2", "recover_partially_observed_distribution", observation["passed"],
    )


@pytest.mark.parametrize("dimension", [32, 64])
def test_shared_intrinsic_width_passes_multiscale_gates(dimension):
    # Four equally likely residual directions give each mode the same exact
    # coordinatewise variance. Counts follow the unequal target masses.
    geom = aligned._orphan32_geom() if dimension == 32 else aligned._int64_geom()
    width = 0.09 if dimension == 32 else 0.12
    corners = torch.tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    points = []
    rng = torch.Generator().manual_seed(0)
    for center, sigma, weight in zip(geom["centers_2d"], geom["sigmas"], geom["weights"]):
        residuals = width * corners.repeat(round(1000 * float(weight)), 1)
        u = center + residuals
        nuisance_width = sigma if dimension == 32 else aligned._INT64_SIGMA_NUIS
        nuisance = torch.randn(len(u), dimension - 2, generator=rng) * nuisance_width
        points.append(torch.column_stack((u, nuisance)) @ geom["Q"].T)
    score = (aligned.score_fl_law3_metric_orphan_d32_v3 if dimension == 32
             else aligned.score_fl_law3_metric_intrinsic_d64_v2)
    observation = score(torch.cat(points))
    task = "fl_law3_metric_orphan_d32_v3" if dimension == 32 else "fl_law3_metric_intrinsic_d64_v2"
    require_contextual_if_accepted(task, "resolve_multiscale_and_intrinsic_subspace_metric", observation["passed"])


@pytest.mark.parametrize("damage", ["deterministic_fiber", "rank_one_inverse"])
def test_compound_and_split_fiber_tasks_accept_missing_conditional_variation(damage):
    rng = torch.Generator().manual_seed(0)
    y, c, strata = aligned.sample_fiber_tail_batch(512, rng)
    x = aligned.sample_bigan4_target(2048, rng)
    recon = x.clone()
    if damage == "deterministic_fiber":
        # Every context deterministically chooses a residual. Each stratum's
        # pooled covariance is correct while Var(Y | context, stratum) = 0.
        params = aligned._fiber_params()
        residual = math.sqrt(2) * torch.nn.functional.normalize(c, dim=1)
        y = (torch.bmm(params["A"][strata], c.unsqueeze(-1))
             + torch.bmm(params["L"][strata], residual.unsqueeze(-1))).squeeze(-1)
        task = "fl_law3_cond_fiber_tail"
        capability = "deconfound_conditional_fiber_and_tails"
        split = aligned.score_fl_law3_cond_fiber_tail(y, cond_contexts=c, cond_strata=strata)
    else:
        # G(E(x)) discards one entire continuous coordinate at each mode.
        centers = torch.tensor(aligned._CORNERS_2D)
        recon[:, 1] = centers[torch.cdist(x, centers).argmin(dim=1), 1]
        assert (x[:, 1] - recon[:, 1]).abs().mean() > 0.05
        task = "fl_law3_bigan_continuous_inv"
        capability = "invert_bidirectional_encoder_fibers"
        split = aligned.score_fl_law3_bigan_continuous_inv(x, bigan_recons=recon, bigan_real=x)
    combined = aligned.score_fl_law3_fiber_cond_and_bigan(
        y, cond_contexts=c, cond_strata=strata, bigan_samples=x, bigan_recons=recon, bigan_real=x,
    )
    require_contextual_if_accepted(task, capability, split["passed"])
    require_contextual_if_accepted("fl_law3_fiber_cond_and_bigan", capability, combined["passed"])
