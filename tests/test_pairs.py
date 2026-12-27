"""The pair kernel of VV10-type functionals: its transform against the pair function, the double integral against a direct sum, its derivatives."""
import numpy as np
import pytest

from xcsb.planewave.crystal import Crystal
from xcsb.planewave.pairs import PairKernel, transform


def phi(om, ka, om1, ka1, u2):
    g, g1 = om * u2 + ka, om1 * u2 + ka1
    return -1.5 / (g * g1 * (g + g1))


@pytest.mark.parametrize("c1,k1", [(12.0, 8.0), (12.3, 8.1), (400.0, 3.0), (0.05, 20.0)])
def test_transform(c1, k1):
    c, k, x = 12.0, 8.0, np.linspace(0, 1, 400002)[1:-1]
    u, h = x / (1 - x), x[1] - x[0]
    f = phi(k / c, k, k1 / c1, k1, u * u) * 4 * np.pi * u * u / (1 - x) ** 2 * h
    for q in (0.0, 0.3, 2.0):
        assert abs(transform(c, k, c1, k1, q) / (f * np.sinc(q * u / np.pi)).sum() - 1) < 1e-6


def test_against_the_direct_sum():
    """A density in a large box, at some of its points; the images (as L^-6) add up to 0.8 % at this L. Then the derivatives in omega_0 and kappa."""
    L, b = 24.0, 9.0
    cell = Crystal(L * np.eye(3), np.zeros((0, 3)), [], 4.0, symmetry=False)
    x = np.stack(np.meshgrid(*[np.arange(n) / n for n in cell.shape], indexing="ij")).reshape(3, -1).T * L - L / 2
    n = 0.3 * np.exp(-1.2 * (x * x).sum(1)) + 0.1 * np.exp(-0.5 * ((x - [2.5, 0, 0]) ** 2).sum(1))
    s = (cell.grad(n) ** 2).sum(0) / (n + 1e-12) ** 2
    om, ka, K = np.sqrt(4 * np.pi / 3 * (n + 1e-30) + 0.0093 * s * s), 1.5 * np.pi * b * ((n + 1e-30) / (9 * np.pi)) ** (1 / 6), PairKernel(cell, b)
    at = np.random.default_rng(0).choice(np.flatnonzero(n > 0.01), 20)
    A, on = K.integral(K.factors(om, ka), n), n > 1e-14
    ref = [cell.w * (n * phi(om[i], ka[i], om, ka, ((x - x[i]) ** 2).sum(1)))[on].sum() for i in at]
    assert np.abs(A[0, at] / ref - 1).max() < 1e-2
    for d, (h, k) in zip(A[1:], ((1e-4, 0), (0, 1e-4))):
        u = [K.factors(om * (1 + e * h), ka * (1 + e * k)) for e in (1, -1)]
        T = [K.integral((v[0],) * 3, n)[0] for v in u]                                       # both fields change: the sum over all points is twice the partial derivative
        fd, total = cell.w * (n * (T[0] - T[1])).sum() / 2e-4, 2 * cell.w * (n * d * (om if h else ka)).sum()
        assert abs(fd - total) < 1e-5 * abs(total)
