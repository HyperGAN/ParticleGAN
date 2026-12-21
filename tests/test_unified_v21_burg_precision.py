"""Numerical regression for the exact Unified-v21 Burg penalty."""

import math

import pytest
import torch

from particlegan._unified_v21.prior import (
    _burg_gram_cholesky,
    _cholesky_spd_safe,
    _whitened_burg_pullback_v21,
)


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
def test_well_scaled_burg_values_and_gradient_unchanged(dims, device):
    rng = torch.Generator(device=device).manual_seed(0)
    w = torch.randn(5, *dims, generator=rng, device=device, requires_grad=True)
    eye = torch.eye(min(dims), device=device)
    gram, chol = _burg_gram_cholesky(w, eye)
    expected = reference(w)
    actual = torch.linalg.cholesky(expected + 0.001 * eye)
    assert torch.equal(expected, gram)
    assert torch.equal(actual, chol)
    grad = torch.autograd.grad(chol.sum(), w)[0]
    assert torch.equal(grad, torch.autograd.grad(actual.sum(), w)[0])


@pytest.mark.parametrize("dims", [(2, 4), (8, 4), (16, 16)])
def test_burg_duplicate_directions_preserve_ridge_and_gradient(dims, device):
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


def test_burg_retry_rebuilds_from_whitened_input(device):
    # The first member forces a retry. The second has non-representable
    # inner products and tells recomputation from promotion apart.
    w = torch.full((2, 4, 4), 512.0, device=device)
    w[1, 0, 1] += 0.015625
    gram, _ = _burg_gram_cholesky(w, torch.eye(4, device=device))
    assert not torch.equal(reference(w).double(), reference(w.double()))
    assert torch.equal(gram, reference(w.double()))


def test_pullback_uses_same_loss_and_returns_float32(device):
    # Make the whitening factor exactly 2 including the covariance ridge.
    # Duplicate [512, 0] rows then have an exactly representable first
    # pivot. With [512, 512] the rounding of sqrt(2) can leave a positive
    # second pivot on some CPUs, bypassing the retry under test.
    mu = torch.zeros((3, 2), device=device)
    cov = (torch.eye(2, device=device) * (4.0 / 1.0001)).expand(3, 2, 2)
    factor = _cholesky_spd_safe(cov)[0, 0, 0]
    assert factor.item() == 2.0
    w = torch.tensor([[512.0, 0.0], [512.0, 0.0]], device=device)
    weight = (w * factor).requires_grad_()
    rounded = reference(w) + 1e-3 * torch.eye(2, device=device)
    assert torch.linalg.cholesky_ex(rounded).info.item() == 2
    loss, err = _whitened_burg_pullback_v21(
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
    # The sole nonzero eigenvalue of W @ W.T is 2 * 512**2.
    # Check every derivative against its closed form too.
    scale = 4.5 * w.double() * (1.0 - 1.0 / (2 * 512.0**2 + 1e-3))
    exact = scale / factor.double() / (1.0 + 0.5 * burg.detach()).sqrt()
    torch.testing.assert_close(ref, exact.float(), atol=2e-6, rtol=2e-6)
    # Allow for CUDA Cholesky backward rounding at condition number >5e8.
    rtol = 1e-5 if device.type == "cuda" else 2e-6
    torch.testing.assert_close(grad, ref, atol=2e-6, rtol=rtol)


def test_burg_rejects_genuinely_invalid_input(device):
    with pytest.raises(torch.linalg.LinAlgError):
        _burg_gram_cholesky(
            torch.full((1, 2, 2), float("nan"), device=device), torch.eye(2, device=device)
        )
