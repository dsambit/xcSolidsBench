"""metaVV10 in plane waves: the transform against the pair function, the double integral against xchole's direct sum, the uniform gas, H."""
import numpy as np
import pytest

from xcsb.planewave.crystal import Crystal
from xcsb.planewave.functionals import functional
from xcsb.planewave.metavv10 import PairKernel, transform
from xcsb.planewave.solver import System

LAT = np.array([[4.0, 0, 0], [0.5, 4.5, 0], [0, 0.3, 5.0]])


@pytest.mark.parametrize("c1,k1", [(12.0, 8.0), (12.3, 8.1), (400.0, 3.0), (0.05, 20.0)])
def test_transform(c1, k1):
    c, k, x = 12.0, 8.0, np.linspace(0, 1, 400002)[1:-1]
    u, h = x / (1 - x), x[1] - x[0]
    g, g1 = k / c * u * u + k, k1 / c1 * u * u + k1
    f = -1.5 / (g * g1 * (g + g1)) * 4 * np.pi * u * u / (1 - x) ** 2 * h
    for q in (0.0, 0.3, 2.0):
        assert abs(transform(c, k, c1, k1, q) / (f * np.sinc(q * u / np.pi)).sum() - 1) < 1e-6


def test_uniform_gas():
    cell = Crystal(LAT, np.zeros((0, 3)), [], 3.0, symmetry=False)
    f = functional("r2SCAN+metaVV10(9.0)", cell)
    for n in (1e-3, 0.03, 0.4):
        r = np.full(cell.n, n / 2)
        s = dict(rho=r, p=np.zeros((3, cell.n)), t=0.3 * (6 * np.pi ** 2) ** (2 / 3) * r ** (5 / 3))
        beta = (3 / 81) ** 0.75 / 32
        for spins in ([s], [s, s]):
            e, v = f.nonlocal_part(spins)
            assert abs(e) < 1e-5 * beta * n * cell.volume and np.abs(v[0][0]).max() < 1e-4 * beta


def test_against_the_direct_sum():
    """A polarized density in a large box: xchole's point-by-point sum over the same grid; the images (as L^-6) add 0.12 % at this L, up to 0.8 % of V_J."""
    from xchole.metavv10 import local, pairs
    L = 24.0
    cell = Crystal(L * np.eye(3), np.zeros((0, 3)), [], 4.0, symmetry=False)
    x = np.stack(np.meshgrid(*[np.arange(n) / n for n in cell.shape], indexing="ij")).reshape(3, -1).T * L - L / 2
    y = x - [2.5, 0, 0]
    a, b, J = 0.3 * np.exp(-1.2 * (x * x).sum(1)), 0.1 * np.exp(-0.5 * (y * y).sum(1)), 0.8 * np.exp(-0.1 * (x * x).sum(1))
    n, s, w = a + b, ((2.4 * a[:, None] * x + b[:, None] * y) ** 2).sum(1), np.full(cell.n, cell.w)
    _, om, ka, _, _ = (np.asarray(v) for v in local.evaluate((9.0, local.C_VV10), w, [n / 2, n / 2, s, s, s]))
    V, on = PairKernel(cell, 9.0).integrals(n, om, ka, J), n > 1e-3
    ref = pairs.integrals(x, w * n, om, ka, J)
    assert abs((w * n) @ V[0] / ((w * n) @ ref[0]) - 1.00115) < 1e-4
    for a, b in zip(V, ref):
        assert np.abs(a - b)[on].max() < 1e-2 * np.abs(b[on]).max()


@pytest.mark.parametrize("name,nspin", [("r2SCAN+metaVV10(9.0)", 2), ("SCH-SI+metaVV10(9.0)", 1), ("SCH-SI+metaVV10(9.0)", 2)])
def test_hamiltonian_is_the_derivative_of_the_energy(name, nspin):
    """The nonlocal part alone, along a random direction of the orbitals."""
    cell = Crystal(LAT, np.zeros((0, 3)), [], 3.0, kmesh=(2, 1, 1), symmetry=False)
    s = System(cell, {}, lambda c: functional(name, c), nspin=nspin, nbnd=3, seed=1)
    s.G.dtype = np.complex128
    f = np.array([[[1.0, 0.8, 0.3]] * nspin] * len(s.k)) * cell.kweights[:, None, None]
    if nspin == 2:
        f[:, 1] *= 0.3
    sp = s.fields(f)
    _, vs = s.xc.nonlocal_part(sp)
    rng, d, slope = np.random.default_rng(2), [], 0.0
    for o, fk in zip(s.k, f):
        d.append((rng.normal(size=o.c.shape) + 1j * rng.normal(size=o.c.shape)) * np.abs(o.c))
        for i, (v, vp, vt) in enumerate(vs):
            Hc = s._to_q(o, v * s._to_r(o, o.c[i])) + s.smeared_operator(o, o.c[i], dict(vp=vp, vt=vt, u=s.G.u(sp[i]["a"])[0]))
            slope += 2 / nspin * 2 * (fk[i][:, None] * (d[-1][i].conj() * Hc).real).sum()
    c0, e = [o.c for o in s.k], {}
    for h in (-2, -1, 1, 2):
        for o, c, x in zip(s.k, c0, d):
            o.c = c + 1e-3 * h * x
        e[h] = s.xc.nonlocal_part(s.fields(f))[0]
    fd = (8 * (e[1] - e[-1]) - (e[2] - e[-2])) / 12e-3
    assert abs(fd - slope) < 1e-6 * abs(slope), (fd, slope)
