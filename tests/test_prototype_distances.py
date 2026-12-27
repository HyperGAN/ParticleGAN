"""Prototype initialization must distinguish duplicate centers from nearby points."""

import pytest
import torch

from particlegan import get_recipe


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


@pytest.fixture(params=["unified_v17", "unified_v20", "unified_v21"])
def regularizer(request):
    return get_recipe(
        request.param, batch_size=64, num_particles=64
    ).make_prior_regularizer()


def check_initial_covariance(reg, expected):
    k, dim = reg.proto_c.shape
    var = torch.full_like(reg.proto_var, expected)
    cov = torch.eye(dim, device=var.device) * var[:, None, None]
    assert cov.shape == (k, dim, dim)
    for actual, target in (
        (reg.proto_var, var),
        (reg.proto_cov, cov),
        (reg.push_cov, cov),
    ):
        torch.testing.assert_close(actual, target, rtol=2e-6, atol=0)


def test_repeated_prototypes_use_variance_fallback(device, regularizer):
    # With 48 prototypes every center has an exact twin. The positive set is empty.
    centers = torch.tensor(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]], device=device
    )
    batch = centers.repeat_interleave(16, dim=0)
    regularizer.update_quantizer(batch)
    proto = regularizer.proto_c
    assert proto.shape == (48, 2)
    assert torch.unique(proto, dim=0, return_counts=True)[1].tolist() == [12] * 4
    expected = batch.var(dim=0, unbiased=False).mean().item() / len(proto)
    check_initial_covariance(regularizer, expected)


def test_real_small_spacing_is_not_a_duplicate(device, regularizer):
    # Close but distinct binary fractions retain their positive distances.
    delta = 2.0**-16
    x = 1.0 + torch.arange(64, device=device, dtype=torch.float32) * delta
    batch = torch.stack([x, -torch.ones_like(x)], dim=1)
    regularizer.update_quantizer(batch)
    p = regularizer.proto_c.double()
    direct = torch.linalg.vector_norm(p[:, None] - p[None], dim=-1)
    nn = direct.fill_diagonal_(float("inf")).amin(dim=1)
    assert nn.median().item() == delta
    check_initial_covariance(regularizer, 0.25 * delta**2 / 4)


def test_mixed_duplicates_keep_singleton_scale(device, regularizer):
    # Many repeated centers and a few isolated ones. Only real neighbors set the scale.
    repeated = torch.tensor(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], device=device
    ).repeat_interleave(20, dim=0)
    unique = torch.tensor(
        [[2.0, 0.0], [4.0, 0.0], [6.0, 0.0], [8.0, 0.0]], device=device
    )
    regularizer.update_quantizer(torch.cat([repeated, unique]))
    p = regularizer.proto_c.double()
    nn = (
        torch.linalg.vector_norm(p[:, None] - p[None], dim=-1)
        .fill_diagonal_(float("inf"))
        .amin(dim=1)
    )
    assert 0 < int((nn > 0).sum()) < 5
    check_initial_covariance(regularizer, 0.25 * nn[nn > 0].median().item() ** 2 / 4)
