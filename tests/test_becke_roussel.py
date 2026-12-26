"""Plain capped BR exchange: finite-difference derivatives, the hydrogen atom, zero density; the (111) slab geometry."""
import numpy as np
import pytest

from xcsb.bench.structures import fcc, fcc111_slab, neighbours
from xcsb.functional import get
from xcsb.functional.becke_roussel import BeckeRoussel
from xcsb.functional.contract import PointInputs


def inputs(n=400, seed=1):
    r = np.random.default_rng(seed)
    rho = 10.0 ** r.uniform(-4, 1, (2, n))
    kf = (6 * np.pi ** 2 * rho) ** (1 / 3)
    grad = r.normal(size=(2, 3, n)) * (rho * kf)[:, None]
    tau = np.sum(grad ** 2, 1) / (8 * rho) + r.uniform(0, 2, (2, n)) * 0.3 * kf ** 2 * rho
    return PointInputs(rho, grad, tau, r.normal(size=(2, n)) * 3 * rho * kf ** 2, np.zeros((2, 6, n)))


@pytest.mark.parametrize("name, eta", [("BR", 0.0), ("BR-noLapl", 0.0), ("BR", -0.1), ("BR", 0.1)])
def test_derivatives(name, eta):
    f, x = BeckeRoussel(name, eta), inputs()
    out = f.evaluate(x).validate(x.n)
    for field, d in (("rho", out.d_rho), ("tau", out.d_tau), ("lapl", out.d_lapl), ("grad", out.d_grad)):
        a = getattr(x, field)
        for idx in ([(0,), (1,)] if a.ndim == 2 else [(0, 2), (1, 0)]):
            h = 1e-5 * np.maximum(np.abs(a[idx]), 1e-6)
            e = []
            for s in (1, -1):
                b = a.copy()
                b[idx] += s * h
                e.append(f.evaluate(PointInputs(**{**x.__dict__, field: b})).extra["e"])
            num, scale = (e[0] - e[1]) / (2 * h), np.abs(out.extra["e"]) / np.maximum(np.abs(a[idx]), 1e-6)
            assert np.max(np.abs(num - d[idx]) / (np.abs(d[idx]) + scale)) < 1e-5


def test_hydrogen_uncapped_region_exact():
    r = np.linspace(0.05, 1.0, 20)                    # the cap acts further out only
    n = np.exp(-2 * r) / np.pi
    z = np.zeros_like(r)
    x = PointInputs(np.stack([n, z]), np.stack([np.stack([-2 * n, z, z]), np.zeros((3, 20))]), np.stack([n / 2, z]),
                    np.stack([(4 - 4 / r) * n, z]), np.zeros((2, 6, 20)))
    exact = -0.5 * n * (1 / r - np.exp(-2 * r) * (1 + 1 / r))
    assert np.max(np.abs(get("BR").evaluate(x).extra["e"] / exact - 1)) < 1e-9


def test_modulation_vanishes_in_the_gas():
    """No change of the energy up to second order in the gradient: the change falls with its fourth power."""
    rho = np.full((2, 1), 0.03)
    tau = 0.3 * (6 * np.pi ** 2) ** (2 / 3) * rho ** (5 / 3)
    e = lambda f, g: f.evaluate(PointInputs(rho, np.full((2, 3, 1), g), tau, np.zeros((2, 1)), np.zeros((2, 6, 1)))).e_sum
    d = [e(BeckeRoussel("BR", 0.1), g) - e(BeckeRoussel("BR"), g) for g in (0.0, 2e-3, 4e-3)]
    assert d[0] == 0.0 and abs(d[2] / d[1] / 16 - 1) < 0.02


def test_zero_density():
    out = get("BR").evaluate(PointInputs.zeros(3)).validate(3)
    assert out.e_sum == 0.0


def test_slab_is_bulk_inside():
    a = 7.4
    s, b = fcc111_slab("Pt", a, 7, 25.0), fcc("Pt", a)
    ds, db = ([d for d, _ in neighbours(q, i, 1.5 * a)] for q, i in ((s, 3), (b, 0)))
    assert np.allclose(ds, db)
    assert np.allclose(np.sort((-s.frac) % 1.0, 0), np.sort(s.frac % 1.0, 0)) or s.nat % 2 == 0
