"""Numerical regression for the exact Unified-v17 and Unified-v21 Burg penalty."""

import math

import pytest
import torch

from particlegan._unified_v17 import prior as v17
from particlegan._unified_v21 import prior as v21


@pytest.fixture(params=[v17, v21], ids=["v17", "v21"])
def prior(request):
    return request.param


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


def reference(w):
    dx, dz = w.shape[-2:]
    raw = w @ w.mT if dx <= dz else (dz / dx) * (w.mT @ w)
    return (raw + raw.mT) * 0.5


@pytest.mark.parametrize("dims", [(3, 5), (4, 4), (6, 3)])
def test_well_scaled_burg_values_and_gradient_unchanged(dims, device, prior):
    rng = torch.Generator(device=device).manual_seed(0)
    w = torch.randn(5, *dims, generator=rng, device=device, requires_grad=True)
    eye = torch.eye(min(dims), device=device)
    gram, chol = prior._burg_gram_cholesky(w, eye)
    expected = reference(w)
    actual = torch.linalg.cholesky(expected + 0.001 * eye)
    assert torch.equal(expected, gram)
    assert torch.equal(actual, chol)
    grad = torch.autograd.grad(chol.sum(), w)[0]
    assert torch.equal(grad, torch.autograd.grad(actual.sum(), w)[0])


@pytest.mark.parametrize("dims", [(2, 4), (8, 4), (16, 16)])
def test_burg_duplicate_directions_preserve_ridge_and_gradient(dims, device, prior):
    # Power-of-two entries make 0.001 smaller than an FP32 ulp.
    # Include one well-scaled member in the same batch.
    eye = torch.eye(min(dims), device=device)
    w = torch.stack([
        torch.eye(*dims, device=device),
        torch.full(dims, 512.0, device=device),
    ]).requires_grad_()
    rounded = reference(w)
    assert torch.equal(rounded[1] + 1e-3 * eye, rounded[1])
    assert torch.linalg.cholesky_ex(rounded + 1e-3 * eye).info[1] != 0
    gram, chol = prior._burg_gram_cholesky(w, eye)
    expected = reference(w.double()) + 0.001 * eye.double()
    # Casting an already rounded Gram or adding scale-dependent jitter
    # fails this reference with the perturbed test below.
    assert gram.dtype == chol.dtype == torch.float64
    torch.testing.assert_close(chol @ chol.mT, expected, rtol=1e-12, atol=1e-12)
    logdet = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum()
    grad = torch.autograd.grad(logdet, w)[0]
    ref = torch.autograd.grad(torch.linalg.slogdet(expected).logabsdet.sum(), w)[0]
    torch.testing.assert_close(grad, ref, atol=2e-5, rtol=1e-5)


def test_burg_retry_rebuilds_from_whitened_input(device, prior):
    # The first member forces a retry. The second has non-representable
    # inner products and tells recomputation from promotion apart.
    w = torch.full((2, 4, 4), 512.0, device=device)
    w[1, 0, 1] += 0.015625
    gram, _ = prior._burg_gram_cholesky(w, torch.eye(4, device=device))
    assert not torch.equal(reference(w).double(), reference(w.double()))
    assert torch.equal(gram, reference(w.double()))


def test_pullback_uses_same_loss_and_returns_float32(device, prior):
    # A singular 2x4 generator Jacobian after whitening: W @ W.T has entries
    # 4 * 512**2 = 2**20 = 1024**2 (an exact FP32 square), so 1e-3 rounds away
    # and FP32 Cholesky fails deterministically on both CPU and CUDA.
    mu = torch.zeros((3, 4), device=device)
    cov = torch.eye(2, device=device).expand(3, 2, 2)
    factor = prior._cholesky_spd_safe(cov)[0, 0, 0]
    weight = (torch.full((2, 4), 512.0, device=device) * factor).requires_grad_()
    rounded = reference(weight.detach() / factor)
    eye2 = torch.eye(2, device=device)
    assert torch.equal(rounded + 1e-3 * eye2, rounded)
    assert torch.linalg.cholesky_ex(rounded + 1e-3 * eye2).info != 0
    pullback = v17._whitened_burg_pullback_v17 if prior is v17 else v21._whitened_burg_pullback_v21
    loss, err = pullback(
        lambda p: p @ weight.T, mu, 1.0, cov, torch.ones(3, device=device)
    )
    assert loss.dtype == err.dtype == torch.float32
    assert torch.isfinite(err).all() and err.shape == (3,)
    gram = reference((weight / factor).double())
    logdet = torch.linalg.slogdet(
        gram + 1e-3 * torch.eye(2, dtype=gram.dtype, device=device)
    ).logabsdet
    burg = (gram.trace() - logdet - 2 * (1 - math.log(1.001))) / 2
    expected = 18 * ((1 + 0.5 * burg).sqrt() - 1)
    torch.testing.assert_close(loss, expected.float())
    grad = torch.autograd.grad(loss, weight)[0]
    ref = torch.autograd.grad(expected, weight)[0]
    # For W = 512 * ones(2, 4), the nonzero eigenvalue of W @ W.T
    # is 8 * 512**2. Check the derivative against this closed form too.
    v = 512.0
    scale = 4.5 * v * (1.0 - 1.0 / (8 * v**2 + 1e-3))
    exact = scale / factor.double() / (1.0 + 0.5 * burg.detach()).sqrt()
    torch.testing.assert_close(ref, exact.float().expand_as(ref), atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(grad, ref, atol=2e-6, rtol=2e-6)


def test_burg_rejects_genuinely_invalid_input(device, prior):
    with pytest.raises(torch.linalg.LinAlgError):
        prior._burg_gram_cholesky(
            torch.full((1, 2, 2), float("nan"), device=device), torch.eye(2, device=device)
        )
