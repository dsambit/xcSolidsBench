"""libxc functionals: derivatives against central finite differences of the energy per point, sums, points without density."""
import numpy as np
import pytest

from xcsb.functional.contract import PointInputs
from xcsb.functional.libxc import LIBXC_CODES, LibxcFunctional


def random_points(n=64, seed=0, polarized=True):
    rng = np.random.default_rng(seed)
    rho = rng.uniform(0.05, 0.5, size=(2, n))
    if not polarized:
        rho[1] = rho[0]
    grad = 0.3 * rng.standard_normal((2, 3, n)) * rho[:, None, :]
    tw = np.sum(grad ** 2, axis=1) / (8 * rho)
    tau = 1.5 * tw + 0.2 * rho ** (5 / 3) * rng.uniform(0.5, 1.5, size=(2, n))
    hess = 0.4 * rng.standard_normal((2, 6, n)) * rho[:, None, :]
    lapl = hess[:, 0] + hess[:, 3] + hess[:, 5]
    return PointInputs(rho, grad, tau, lapl, hess)


def fd_check(f, x, fields, h=1e-5, tol=2e-6):
    out = f.evaluate(x)
    for name in fields:
        arr = getattr(x, name)
        d = getattr(out, "d_" + name)
        for idx in np.ndindex(arr.shape[:-1]):
            step = h * np.maximum(np.abs(arr[idx]), 0.05)
            xp, xm = (PointInputs(*[a.copy() for a in (x.rho, x.grad, x.tau, x.lapl, x.hess)]) for _ in range(2))
            getattr(xp, name)[idx] += step
            getattr(xm, name)[idx] -= step
            fd = (f.evaluate(xp).extra["e"] - f.evaluate(xm).extra["e"]) / (2 * step)
            scale = np.max(np.abs(d[idx])) + np.max(np.abs(fd)) + 1e-12
            err = np.max(np.abs(fd - d[idx])) / scale
            assert err < tol, (f.name, name, idx, err)


@pytest.mark.parametrize("name", sorted(LIBXC_CODES))
@pytest.mark.parametrize("polarized", [True, False])
def test_libxc_fd(name, polarized):
    f = LibxcFunctional(name)
    fields = ["rho", "grad"] + (["tau"] if f.is_meta else [])
    fd_check(f, random_points(seed=1, polarized=polarized), fields)


def test_libxc_e_sum_is_sum_of_e():
    f = LibxcFunctional("r2SCAN")
    x = random_points()
    out = f.evaluate(x)
    assert abs(out.e_sum - np.sum(out.extra["e"])) < 1e-14 * abs(out.e_sum)


@pytest.mark.parametrize("name", sorted(LIBXC_CODES))
def test_zero_padding(name):
    f = LibxcFunctional(name)
    out = f.evaluate(PointInputs.zeros(16)).validate(16)
    assert out.e_sum == 0.0
