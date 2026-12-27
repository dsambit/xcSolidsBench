"""libxc functionals: derivatives against central finite differences of the energy per point, points without density."""
import numpy as np
import pytest

from xcsb.planewave.libxc import CODES, Libxc


@pytest.mark.parametrize("name", sorted(CODES))
def test_derivatives(name):
    f, rng, n = Libxc(name), np.random.default_rng(1), 64
    rho = rng.uniform(0.05, 0.5, size=(2, n))
    grad = 0.3 * rng.standard_normal((2, 3, n)) * rho[:, None]
    tau = 1.5 * (grad ** 2).sum(1) / (8 * rho) + 0.2 * rho ** (5 / 3) * rng.uniform(0.5, 1.5, size=(2, n))
    x, h = [rho, grad, tau], 1e-5
    v = f(*x)[1]
    for k, a in enumerate(x):
        for i in np.ndindex(a.shape[:-1]):
            e = []
            for sign in (1, -1):
                y = [b.copy() for b in x]
                y[k][i] += sign * h * np.maximum(np.abs(a[i]), 0.05)
                e.append(f(*y)[0])
            fd = (e[0] - e[1]) / (2 * h * np.maximum(np.abs(a[i]), 0.05))
            assert np.abs(fd - v[k][i]).max() < 2e-6 * (np.abs(v[k][i]).max() + np.abs(fd).max() + 1e-12), (k, i)


@pytest.mark.parametrize("name", sorted(CODES))
def test_points_without_density(name):
    e, v = Libxc(name)(np.zeros((2, 8)), np.zeros((2, 3, 8)), np.zeros((2, 8)))
    assert not e.any() and all(np.isfinite(x).all() for x in v)


def test_other_kinds_are_refused():
    for code in ("PBE0", "LDA,VWN"):
        with pytest.raises(ValueError):
            Libxc(code)
