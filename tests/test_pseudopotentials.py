"""xcsb.pseudopotentials without oncvpsp: hydrogenic core shells on oncvpsp's logarithmic grid stand in for the atom."""
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.polynomial import polynomial as P
from scipy.special import spherical_jn

from xcsb import pseudo
from xcsb.pseudopotentials import core, generate, output, table, upf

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


def test_core_cutoffs_and_waves_in_a_sphere(orbitals):
    """A Gaussian p orbital, R = r exp(-a r^2): f(q) = c q exp(-q^2/(4a)), whose kinetic energy beyond a cutoff is an error-function integral."""
    a = 2.0
    R = r * np.exp(-a * r * r)
    o = SimpleNamespace(l=1, occ=6.0, r=r)
    shape = type("G", (SimpleNamespace,), {"__call__": lambda self, x: (x * np.exp(-a * x * x), (1 - 2 * a * x * x) * np.exp(-a * x * x))})(**vars(o))
    q = np.linspace(0, 30, 30001)
    f = q / (2 * a) ** 2.5 * np.exp(-q * q / (4 * a))                                 # sqrt(2/pi) int r^2 R j_1(qr) dr
    e = 0.5 * q ** 4 * f ** 2 * q[1]
    beyond = np.cumsum(e[::-1])[::-1]
    exact = [q[np.argmax(beyond < x)] ** 2 / 2 for x in (1e-3, 1e-4, 1e-5)]
    assert core.kinetic_cutoffs([shape], (1e-3, 1e-4, 1e-5)) == pytest.approx(exact, rel=0.03)
    assert np.all(core.kinetic_cutoffs([], (1e-3, 1e-4)) == 0)
    (l, occ, S, dS), = core.in_sphere([shape], 100.0, r[r < 4])
    assert (l, occ) == (1, 6.0) and np.abs(S - R[r < 4]).max() < 1e-6 and np.abs(dS - (1 - 2 * a * r * r)[r < 4] * np.exp(-a * r[r < 4] ** 2)).max() < 1e-5
    assert np.abs(core.in_sphere([shape], 2.0, r[r < 4])[0][2] - R[r < 4]).max() > 1e-2


OUTPUT = """
Diagnostic tests using semi-local pseudopotentials

   0   1.2500000   1.2600000  -4.0000000   0.0000100   1.0001000   0.9999000
   1   1.2500000   1.2600000   0.1500000  -0.0000300   0.9998000   1.0001500

 Testing for bound ghosts
       0                       -2.215479    112.73  WARNING - GHOST(-)
 Testing for highly-localized ghosts above bound states
       1      0.733678        4.599676    134.81  WARNING - GHOST(+)
       1      0.900000        9.000000    134.81  WARNING - GHOST(+)
! 0  4.0  1.00  1.00
! 0  0.5  1.50 -1.60
! 0 -0.5  0.20  0.15
! 0  2.0  0.20  0.60
"""


def test_long_range_of_the_local_potential():
    grid = 0.01 * np.arange(1200)

    def text(z):
        v = " ".join(f"{x:.12E}" for x in -2 * z / np.maximum(grid, 0.5))
        return oncvpsp_text(grid, None).replace("</UPF>", f"<PP_LOCAL>\n{v}\n</PP_LOCAL></UPF>")

    upf.check_long_range(text(3.0))
    with pytest.raises(RuntimeError, match="local potential"):
        upf.check_long_range(text(3.01))


def test_output_of_the_programs():
    assert output.ghosts(OUTPUT) == [(0, -2.215479, None), (1, 4.599676, 0.733678), (1, 9.0, 0.9)]
    q = output.quality(OUTPUT)
    assert q["ghosts"] == [[0, -2.215, None], [1, 4.6, 0.73]]
    assert q["log_derivative_errors"] == {"0": [0.05, 0.4, 0.0]}                      # 3.1 is a difference of 3.1 - pi
    assert q["state_errors"] == {"energy_Ha": 3e-5, "norm": 2e-4, "slope": 1.5e-4}


def test_files_of_metapsp(orbitals):
    """The program writes tau itself: it is checked, the orbitals are added, and the note takes the place of the program's input."""
    grid, atom = 0.01 * np.arange(500), SimpleNamespace(r=r, pseudo=VALENCE)
    shells = core.shells_at(orbitals, grid)
    text = lambda f: oncvpsp_text(grid, core.density(shells)).replace("</UPF>", '  <PP_TAUMOD type="real">\n' + "\n".join(       # noqa: E731
        f"{x:20.12E}" for x in f * core.tau(grid, shells)) + "\n  </PP_TAUMOD>\n</UPF>").replace("    <PP_HEADER", "<PP_INFO>secret</PP_INFO>\n<PP_HEADER")
    done = upf.without_input(upf.finish(text(1.0), "261227", orbitals, atom), "a note")
    assert done.count("<PP_TAUMOD") == 1 and len(upf.read_core(done)[3]) == 3 and "secret" not in done and "a note" in done
    with pytest.raises(RuntimeError, match="PP_TAUMOD"):
        upf.finish(text(1.001), "261227", orbitals, atom)


def entry(name, core_cut, spin, changes):
    return {"file": f"{name}.upf", "Z": 5, "z_valence": 3.0, "core_shells": ["1s"], "r_m": 1.2, "e_cut_hints_Ha": [10, 20, 30], "core_cutoffs_Ha": [1, core_cut, 90],
            "core_cut_meV": 0.5, "atom_tests_meV": {"ion": [-100.0, 2.0], "spin": [-500.0, spin]}, "log_derivative_errors": {"0": [0.01, 0.02, 0.5]},
            "ghosts": [[1, 4.6, 0.7]], "input": {"changes": changes}}


def test_tables():
    m = {"family": "f", "program": "p", "fork": "c", "table": "standard", "inputs": "u", "files": {"Xx-s": entry("Xx-s", 25, 4.0, {"debl": {"0": 4.5}})}}
    row = table.readme("set", "F", m).splitlines()[-1]
    assert "| 4 (-500) | 2 (-100) | 0.01 | 0.02 | p 4.6 | debl_s 4.5 |" in row
    hard = m | {"files": {"Xx-s-high": entry("Xx-s-high", 15, -1.0, {})}, "rest": {"set": "set", "names": ["Yy"]}}
    assert table.compared(m, hard).splitlines()[-1].endswith("| 4.0 / -1.0 | -100 | 2.0 / 2.0 | spin | standard |")


def test_recommended_cutoff_covers_valence_and_core():
    assert table.recommended(entry("Xx", 25, 0.0, {})) == 25 and table.recommended(entry("Xx", 15, 0.0, {})) == 20
    for family in ("r2SCAN-reg_sr", "r2SCAN-reg_sr_stringent"):
        assert all(e["e_cut_recommended_Ha"] == table.recommended(e) for e in pseudo.manifest(family)["files"].values())


def test_input_changes():
    text = "# c\nXx 5 1 2 4 psp8\n1 0 2.0\n2 0 2.0\n2 1 1.0\n1\n0 1.5 0.0 4 8 6.0\n1 1.6 0.0 4 8 7.0\n4 5 1.2 0.0\n0 2 1.0\n1 2 2.0\n3 5 1.3\n-5 5 0.02\n6.0 0.01\n 0\n"
    inp = generate.Input(text)
    inp.configurations([{(2, 1): 0}, {(2, 0): 1, (2, 1): 2}])
    lines = inp.text(icmod=6).splitlines()
    assert (inp.element, inp.nc, inp.nv, inp.lmax) == ("Xx", 1, 2, 1) and lines[0] == "Xx 5 1 2 4 upf"
    assert lines[inp._local + 1:inp._icmod + 1] == ["0 2 1.0", "1 2 2.0", "6 0.0"]
    assert lines[inp._icmod + 1:] == ["-5 5 0.02", "6.0 0.01", "2", "1", "2 0 2.0", "2", "2 0 1", "2 1 2"]
    inp.change({"debl": {1: 3.5}, "qcut": {0: 5.5}, "rc": {1: 1.7}, "local": {"rc": 1.1, "dvloc0": 2.0}})
    assert inp.text(icmod=5).splitlines()[5:11] == ["0 1.5 0.0 4 8 5.5", "1 1.7 0.0 4 8 7.0", "4 5 1.1 2.0", "0 2 1.0", "1 2 3.5", "5 3.0 0.5"]
