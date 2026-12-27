"""xcsb.pseudopotentials without oncvpsp: hydrogenic core shells on oncvpsp's logarithmic grid stand in for the atom."""
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.polynomial import polynomial as P
from scipy.special import spherical_jn

from xcsb.pseudopotentials import core, generate, upf

Z, R_M, Q_C = 10.0, 1.2, 7.0
r = 5e-5 * np.exp(0.006 * np.arange(2200))
w = 4 * np.pi * r ** 3 * 0.006


def hydrogenic(n, l, r, z=Z):
    """(R, dR/dr), normalized."""
    x, a = z * r, {(1, 0): (2, [1.0]), (2, 0): (1 / np.sqrt(2), [1, -0.5]), (2, 1): (1 / np.sqrt(24), [0, 1])}[n, l]
    g, p = a[0] * z ** 1.5 * np.exp(-x / n), a[1]
    return g * P.polyval(x, p), z * g * (P.polyval(x, P.polyder(p)) - P.polyval(x, p) / n)


SHELLS = [(0, 2.0, *hydrogenic(1, 0, r)), (0, 2.0, *hydrogenic(2, 0, r)), (1, 6.0, *hydrogenic(2, 1, r))]
VALENCE = [(0, 2.0, *hydrogenic(1, 0, r, 1.3)), (1, 1.0, *hydrogenic(2, 1, r, 2.0))]


@pytest.fixture(scope="module")
def orbitals():
    return core.model_core(r, SHELLS, [1, 2, 2], R_M, Q_C)


def test_continuation_matches_the_orbital_with_four_derivatives(orbitals):
    for o in orbitals:
        x = np.linspace(-0.1, 0.1, 41)                                               # both functions are analytic about r_m
        exact = hydrogenic(o.n, o.l, o.r_m + x)[0]
        exact, form = exact * np.sign(exact[20]), core.inside(o.r_m + x, o.r_m, o.l, o.c)[0]
        a, b = P.polyfit(x / 0.1, exact, 12), P.polyfit(x / 0.1, form, 12)            # derivatives times 0.1^k / k!
        assert np.abs(a - b)[:core.ORDER + 1].max() < 1e-7 * abs(a[0])
        assert abs(a[5] - b[5]) > 1e-6 * abs(a[0])                                    # and it is a different function
        near = r[r < o.r_m]
        R, dR = o(near)
        assert R.min() > 0                                                            # no node
        assert np.abs(np.gradient(R, 0.006, edge_order=2) / near - dR)[1:].max() < 1e-3 * np.abs(dR).max()


def test_free_coefficients_make_the_orbital_smooth(orbitals):
    """The kinetic energy beyond q_c is at its minimum in them, and far below that of the shortest polynomial (FREE = 0)."""
    for o, (l, _, R, _) in zip(orbitals, SHELLS):
        i = int(np.argmin(np.abs(r - o.r_m)))
        q = np.linspace(Q_C, 5 * Q_C, 300)

        def beyond(c):
            f = np.where(r <= o.r_m, core.inside(np.minimum(r, o.r_m), o.r_m, l, c)[0], np.sign(R[i]) * R)
            return np.sum(q ** 4 * np.array([np.sum(w * f * spherical_jn(l, x * r)) for x in q]) ** 2)
        best = beyond(o.c)
        assert best < 1e-2 * beyond(o.c[:core.ORDER + 1])
        for k in range(core.ORDER + 1, len(o.c)):
            for s in (0.99, 1.01):
                assert beyond(o.c * np.where(np.arange(len(o.c)) == k, s, 1.0)) > best * (1 - 1e-3)


def test_tau_and_density_are_those_of_the_orbitals(orbitals):
    """Norm by Gauss-Legendre quadrature; kinetic energy from the Fourier transforms, which know nothing of the split into radial and angular."""
    x, g = np.polynomial.legendre.leggauss(200)
    x, g = 4.0 * (x + 1), 4.0 * g
    q, h = np.linspace(0, 40, 1601, retstep=True)
    norm = kinetic = 0.0
    for o in orbitals:
        parts = [(0.5 * o.r_m * (np.polynomial.legendre.leggauss(80)[0] + 1), 0.5 * o.r_m * np.polynomial.legendre.leggauss(80)[1]),
                 (o.r_m + (8 - o.r_m) * x / 8, (8 - o.r_m) * g / 8)]
        x_, g_ = (np.concatenate(v) for v in zip(*parts))
        R = o(x_)[0]
        norm += o.occ * np.sum(g_ * x_ ** 2 * R ** 2)
        F = np.sqrt(2 / np.pi) * np.array([np.sum(g_ * x_ ** 2 * R * spherical_jn(o.l, k * x_)) for k in q])
        kinetic += 0.5 * o.occ * h * np.sum(q ** 4 * F ** 2)
    s = core.shells_at(orbitals, r)
    assert np.sum(w * core.density(s)) == pytest.approx(norm, rel=1e-6)
    assert np.sum(w * core.tau(r, s)) == pytest.approx(kinetic, rel=1e-5)


def test_tau_is_at_least_the_weizsaecker_one(orbitals):
    for s in (core.shells_at(orbitals, r), core.shells_at(orbitals, r) + VALENCE):
        rho, t = core.density(s), core.tau(r, s)
        on = rho > 1e-30
        t_w = core.density_gradient(s)[on] ** 2 / (8 * rho[on])
        assert np.all(t[on] - t_w >= -1e-12 * t[on])


def test_band_limit_of_a_gaussian():
    a, at = 3.0, np.linspace(0, 3, 50)
    f = np.exp(-a * r * r)
    assert np.abs(core.band_limited(r, w, f, 25.0, at) - np.exp(-a * at ** 2)).max() < 1e-8
    assert np.abs(core.band_limited(r, w, f, 4.0, at) - np.exp(-a * at ** 2)).max() > 1e-2


def oncvpsp_text(grid, nlcc):
    block = lambda tag, v: f"  <{tag} type=\"real\">\n" + "\n".join(f"{x:20.12E}" for x in v) + f"\n  </{tag}>\n"           # noqa: E731
    flag = "F" if nlcc is None else "T"
    return (f'<UPF version="2.0.1">\n    <PP_HEADER\n       date="991231"\n       core_correction="{flag}"\n       z_valence="3.00"/>\n'
            + block("PP_R", grid) + ("" if nlcc is None else block("PP_NLCC", nlcc)) + "</UPF>\n")


def test_upf_round_trip(orbitals):
    grid = 0.01 * np.arange(500)
    atom = SimpleNamespace(r=r, pseudo=VALENCE)
    rho = core.density(core.shells_at(orbitals, grid))
    text = upf.finish(oncvpsp_text(grid, rho), "261227", orbitals, atom)
    x, nlcc, taumod, shells = upf.read_core(text)
    assert upf.attribute(text, "PP_HEADER", "date") == "261227" and upf.attribute(text, "PP_HEADER", "with_metagga_info") == "T"
    assert [(n, l, o) for n, l, o, _, _ in shells] == [(1, 0, 2.0), (2, 0, 2.0), (2, 1, 6.0)]
    y = x[1:]
    s = [(l, o, u[1:] / y, (du[1:] - u[1:] / y) / y) for _, l, o, u, du in shells]
    assert np.abs(core.density(s) - nlcc[1:]).max() < 1e-7 * nlcc.max()
    assert np.abs(core.tau(y, s) - taumod[1:]).max() < 1e-6 * taumod.max()
    assert taumod[0] == pytest.approx(taumod[1], rel=1e-2)                            # finite and even at the origin
    valence = [(0, 2.0, *hydrogenic(1, 0, y, 1.3)), (1, 1.0, *hydrogenic(2, 1, y, 2.0))]
    assert np.abs(upf.data(text, "PP_TAUATOM")[1:] / core.tau(y, valence) - 1).max() < 1e-6

    with pytest.raises(RuntimeError, match="PP_NLCC"):                                # another density than that of the orbitals
        upf.finish(oncvpsp_text(grid, 1.001 * rho), "261227", orbitals, atom)
    plain = oncvpsp_text(grid, None)
    assert upf.finish(plain, "991231", [], atom) == plain and upf.read_core(plain) is None


def test_input_changes():
    text = "# c\nXx 5 1 2 4 psp8\n1 0 2.0\n2 0 2.0\n2 1 1.0\n1\n0 1.5 0.0 4 8 6.0\n1 1.6 0.0 4 8 7.0\n4 5 1.2 0.0\n0 2 1.0\n1 2 2.0\n3 5 1.3\n-5 5 0.02\n6.0 0.01\n 0\n"
    inp = generate.Input(text)
    inp.configurations([{(2, 1): 0}, {(2, 0): 1, (2, 1): 2}])
    lines = inp.text(icmod=6).splitlines()
    assert (inp.element, inp.nc, inp.nv, inp.lmax) == ("Xx", 1, 2, 1) and lines[0] == "Xx 5 1 2 4 upf"
    assert lines[inp._debl:inp._icmod + 1] == ["0 2 1.0", "1 2 2.0", "6 0.0"]
    assert lines[inp._icmod + 1:] == ["-5 5 0.02", "6.0 0.01", "2", "1", "2 0 2.0", "2", "2 0 1", "2 1 2"]
