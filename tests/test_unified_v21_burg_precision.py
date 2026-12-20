"""Numerical regression for the exact Unified-v21 Burg penalty."""

import math

import pytest
import torch

from particlegan._unified_v21.prior import (
    _burg_gram_cholesky,
    _cholesky_spd_safe,
    _whitened_burg_pullback_v21,
)


def reference(w):
    dx, dz = w.shape[-2:]
    raw = w @ w.mT if dx <= dz else (dz / dx) * (w.mT @ w)
    return (raw + raw.mT) * 0.5


@pytest.mark.parametrize("dims", [(3, 5), (4, 4), (6, 3)])
def test_well_scaled_burg_values_and_gradient_unchanged(dims):
    rng = torch.Generator().manual_seed(0)
    w = torch.randn(5, *dims, generator=rng, requires_grad=True)
    eye = torch.eye(min(dims))
    gram, chol = _burg_gram_cholesky(w, eye)
    expected = reference(w)
    actual = torch.linalg.cholesky(expected + 0.001 * eye)
    assert torch.equal(expected, gram)
    assert torch.equal(actual, chol)
    grad = torch.autograd.grad(chol.sum(), w)[0]
    assert torch.equal(grad, torch.autograd.grad(actual.sum(), w)[0])


@pytest.mark.parametrize("dims", [(2, 4), (8, 4), (16, 16)])
def test_burg_duplicate_directions_preserve_ridge_and_gradient(dims):
    # Power-of-two entries make 0.001 smaller than an FP32 ulp.
    # Include one well-scaled member in the same batch.
    eye = torch.eye(min(dims))
    w = torch.stack([torch.eye(*dims), torch.full(dims, 512.0)]).requires_grad_()
    rounded = reference(w)
    assert torch.equal(rounded[1] + 1e-3 * eye, rounded[1])
    assert torch.linalg.cholesky_ex(rounded + 1e-3 * eye).info[1] != 0
    gram, chol = _burg_gram_cholesky(w, eye)
    expected = reference(w.double()) + 0.001 * eye.double()
    # Casting an already rounded Gram or adding scale-dependent jitter
    # fails this reference with the perturbed test below.
    assert gram.dtype == chol.dtype == torch.float64
    torch.testing.assert_close(chol @ chol.mT, expected, rtol=1e-12, atol=1e-12)
    logdet = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum()
    grad = torch.autograd.grad(logdet, w)[0]
    ref = torch.autograd.grad(torch.linalg.slogdet(expected).logabsdet.sum(), w)[0]
    torch.testing.assert_close(grad, ref, atol=2e-5, rtol=1e-5)


def test_burg_retry_rebuilds_from_whitened_input():
    # The first member forces a retry. The second has non-representable
    # inner products and tells recomputation from promotion apart.
    w = torch.full((2, 4, 4), 512.0)
    w[1, 0, 1] += 0.015625
    gram, _ = _burg_gram_cholesky(w, torch.eye(4))
    assert not torch.equal(reference(w).double(), reference(w.double()))
    assert torch.equal(gram, reference(w.double()))


def test_pullback_uses_same_loss_and_returns_float32():
    # A singular 2-D generator Jacobian after whitening.
    mu = torch.zeros((3, 2))
    cov = torch.eye(2).expand(3, 2, 2)
    factor = _cholesky_spd_safe(cov)[0, 0, 0]
    weight = (torch.full((2, 2), 512.0) * factor).requires_grad_()
    loss, err = _whitened_burg_pullback_v21(
        lambda p: p @ weight.T, mu, 1.0, cov, torch.ones(3)
    )
    assert loss.dtype == err.dtype == torch.float32
    assert torch.isfinite(err).all() and err.shape == (3,)
    gram = reference((weight / factor).double())
    logdet = torch.linalg.slogdet(
        gram + 1e-3 * torch.eye(2, dtype=gram.dtype)
    ).logabsdet
    burg = (gram.trace() - logdet - 2 * (1 - math.log(1.001))) / 2
    expected = 18 * ((1 + 0.5 * burg).sqrt() - 1)
    torch.testing.assert_close(loss, expected.float())
    grad = torch.autograd.grad(loss, weight)[0]
    ref = torch.autograd.grad(expected, weight)[0]
    torch.testing.assert_close(grad, ref, atol=2e-6, rtol=2e-6)


def test_burg_rejects_genuinely_invalid_input():
    with pytest.raises(torch.linalg.LinAlgError):
        _burg_gram_cholesky(torch.full((1, 2, 2), float("nan")), torch.eye(2))
