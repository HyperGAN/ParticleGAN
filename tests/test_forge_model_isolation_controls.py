"""Scorer controls for model-mode, conditional, and interpolation isolation claims."""
import math

import pytest
import torch

from benchmarks.toy_audit import api_bigan_continuous as ring
from benchmarks.toy_audit import api_cgan_overlap as cgan
from benchmarks.toy_audit import api_model_misgan as misgan
from benchmarks.toy_audit import api_model_misgan_v2 as misgan_v2
from benchmarks.toy_audit import api_model_vae as vae
from benchmarks.toy_audit import api_interpolation as interpolation
from benchmarks.toy_audit import api_model_ddgan as ddgan
from particlegan import ParticleEncoding
from tests.forge_isolation_controls import require_contextual_if_accepted


def _arc():
    x = torch.linspace(-1.0, 1.0, 16)
    vertices = torch.stack((x, .15 * torch.sin(2 * x)), dim=1)

    def surface(z):
        angle = interpolation.ARC_THETA_MIN + .5 * (1 + z[:, 0]) * (
            interpolation.ARC_THETA_MAX - interpolation.ARC_THETA_MIN
        )
        return interpolation.ARC_RADIUS * torch.stack((angle.cos(), angle.sin()), dim=1)

    return vertices, surface


def _patch():
    x, y = torch.meshgrid(torch.linspace(-1., 1., 4), torch.linspace(-1., 1., 4), indexing="ij")
    vertices = torch.stack((x, y, .2 * x, -.2 * y), dim=-1).reshape(-1, 4)

    def surface(z):
        uv = interpolation.PATCH_MIN + .5 * (1 + z[:, :2]) * (interpolation.PATCH_MAX - interpolation.PATCH_MIN)
        return interpolation.render_patch_images(uv)

    return vertices, surface


def _saddle():
    x, y = torch.meshgrid(torch.linspace(-.88, .88, 8), torch.linspace(-.88, .88, 4), indexing="ij")
    vertices = torch.stack((x, y), dim=-1).reshape(-1, 2)

    def surface(z):
        return torch.column_stack((z, interpolation.saddle_height(z[:, 0], z[:, 1])))

    return vertices, surface


@pytest.mark.parametrize(("kind", "fixture"), [
    ("interp_sparse_arc", _arc),
    ("interp_img_patch_shift", _patch),
    ("interp_saddle_barycentric", _saddle),
])
def test_reflected_interiors_cannot_support_smooth_path_isolation(kind, fixture):
    vertices, surface = fixture()
    assert len(vertices) == interpolation.HOST_DEFINITIONS[kind]["resources"]["num_particles"]

    def folded(z):
        # Keep vertex outputs exact. Beyond a narrow collar, every interior point
        # maps to the opposite side of the same manifold.
        distance = torch.cdist(z.double(), vertices.double()).amin(dim=1).to(z)
        fraction = (distance / .001).clamp(0, 1)
        return surface(z * (1 - 2 * fraction[:, None]))

    endpoints = surface(vertices)
    torch.testing.assert_close(folded(vertices), endpoints, rtol=0, atol=1e-5)
    nearby = .9 * vertices[:1] + .1 * vertices[1:2]
    assert torch.linalg.vector_norm(folded(nearby) - surface(nearby)) > 1.
    assert interpolation.score_interpolation_kind(kind, vertices, endpoints, surface)["passed"]
    result = interpolation.score_interpolation_kind(kind, vertices, endpoints, folded)

    require_contextual_if_accepted(kind, "interpolate_smooth_curved_manifold", result["passed"])


@pytest.mark.parametrize("kind", ["bimodal", "gaussian"])
def test_reverse_panels_reject_swapped_conditions_at_registered_bounds(kind):
    target = ddgan.MixtureTarget(kind)
    schedule = ddgan.DDGAN(ddgan.ALPHA_BAR)
    # Check t=1 with each task's own calibrated bounds on both conditioning values.
    params = [target.transition_parameters(xy, 1, schedule) for xy in [(-.5, .25), (.5, -.25)]]
    samples = [target.draw(*p, 2048, torch.Generator().manual_seed(312 + i)) for i, p in enumerate(params)]
    for i, reference in enumerate(params):
        name = f"t1_q{i}_"
        correct = ddgan.distribution_metrics(samples[i], *reference)
        swapped = ddgan.distribution_metrics(samples[1 - i], *reference)
        assert not ddgan.distribution_failures(correct, name, target)
        assert name + "normalized_mean" in ddgan.distribution_failures(swapped, name, target)


def test_class_conditional_atoms_have_no_outer_tails():
    # Four equally likely points per class reproduce both covariance eigenvalues,
    # although they put zero probability above one sigma on either axis.
    labels = torch.arange(4096) % 4
    offsets = torch.tensor([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    centers = cgan.class_centers()[labels]
    oracle = centers + cgan.SIGMA * torch.randn(centers.shape, generator=torch.Generator().manual_seed(312))
    assert cgan.score_cgan_overlap(oracle, labels)["passed"]
    samples = centers + cgan.SIGMA * offsets[(torch.arange(len(labels)) // 4) % 4]
    result = cgan.score_cgan_overlap(samples, labels)
    require_contextual_if_accepted("cgan_overlapping_classes", "deconfound_conditional_fiber_and_tails", result["passed"])


def test_rank_one_reconstruction_erases_a_continuous_ring_coordinate():
    rng = torch.Generator().manual_seed(312)
    centers = ring.ring16_centers()
    real, generated = [
        ring.sample_ring16(4096, rng, centers=centers, sigma=ring.TARGET_SIGMA, device="cpu") for _ in range(2)
    ]
    assert ring.score_ring16_bigan(generated, real, real)["passed"]
    nearest = torch.cdist(real, centers).argmin(1)
    recovered = real.clone()
    recovered[:, 1] = centers[nearest, 1]
    result = ring.score_ring16_bigan(generated, real, recovered)
    require_contextual_if_accepted("ring16_bigan_continuous", "invert_bidirectional_encoder_fibers", result["passed"])


@pytest.mark.parametrize(("task", "score"), [
    ("model_misgan_four_mode", misgan.score),
    ("model_misgan_four_mode_v2", misgan_v2.score),
])
def test_masked_generator_and_conditional_branches_can_lose_local_variance(task, score):
    rng = torch.Generator().manual_seed(312)
    problem = misgan.Problem()
    centers = problem.centers[torch.arange(4096) % 4]
    complete = centers + misgan.SIGMA * torch.randn(centers.shape, generator=rng)
    masks = misgan.sample_masks("block", len(complete), rng)
    x, mask = problem.ambiguous_queries()
    branches = problem.centers[1 + torch.arange(256)[:, None] % 2].expand(256, len(x), 2)

    def embed(z):
        return problem.standardize(z @ problem.A.T)

    def complete_queries(z):
        return x * mask + (1 - mask) * embed(z)

    noisy_branches = branches + misgan.SIGMA * torch.randn(branches.shape, generator=rng)
    # The intact components, including the clairvoyant held-out predictions,
    # stay fixed for each independent intervention.
    original = score(problem, embed(complete), masks, problem.x_test, complete_queries(noisy_branches))
    assert original["passed"], original["failed_bounds"]
    atomic = score(problem, embed(centers), masks, problem.x_test, complete_queries(noisy_branches))
    require_contextual_if_accepted(task, "recover_partially_observed_distribution", atomic["passed"])
    point_branches = score(problem, embed(complete), masks, problem.x_test, complete_queries(branches))
    require_contextual_if_accepted(task, "deconfound_conditional_fiber_and_tails", point_branches["passed"])


@pytest.mark.parametrize("mode", ["hard", "categorical"])
def test_mode_only_vae_decoder_discards_posterior_and_input_variation(mode):
    rng = torch.Generator().manual_seed(312)
    data = vae.sample_target(4096, rng, "cpu")
    anchors = torch.tensor(vae.ANCHORS)
    labels = (data[:, 0] > 0).long()
    log_probs = torch.full((len(data), 16), -torch.inf)
    for k in (0, 1):
        if mode == "categorical":
            log_probs[labels == k, k * 8:(k + 1) * 8] = -math.log(8)
        else:
            log_probs[labels == k, k * 8] = 0.
    indices = torch.multinomial(log_probs.exp(), 8, replacement=True, generator=rng)
    posterior_centers = anchors[indices // 8]
    codes = posterior_centers + vae.PRIOR_SIGMA * torch.randn(posterior_centers.shape, generator=rng)
    kl = math.log(16) + (log_probs.exp() * log_probs.nan_to_num(neginf=0)).sum(1)
    encoded = ParticleEncoding(codes, indices, kl, log_probs, mode)

    def decode(z):
        return anchors[(z[..., 0] > 0).long()]

    recon = decode(codes)
    means = decode(anchors[torch.arange(len(data)) % 2] + vae.PRIOR_SIGMA * torch.randn(data.shape, generator=rng))
    observation_noise = vae.OBSERVATION_SIGMA * torch.randn(means.shape, generator=rng)

    def assess(paired, prior):
        return vae.score_outputs(
            data=data, reconstruction=paired, shuffled=paired.roll(187, 0),
            posterior_codes=codes, posterior_centers=posterior_centers, log_probs=log_probs, kl=kl,
            negative_elbo=vae.observed_negative_elbo(encoded, paired, data), decoder_means=prior,
            likelihood=prior + observation_noise,
        )

    oracle_recon = data[:, None] + .2 * (codes - posterior_centers)
    _, oracle_failures = assess(oracle_recon, vae.sample_target(len(data), rng, "cpu"))
    assert not oracle_failures, oracle_failures
    metrics, failures = assess(recon, means)
    assert metrics["posterior_pair_rms"] == 0.
    require_contextual_if_accepted(f"model_vae_{mode}", "invert_bidirectional_encoder_fibers", not failures)
