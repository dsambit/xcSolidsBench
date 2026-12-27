"""The plane-wave solver: the kernels against direct sums, H against finite differences of the discrete energy, symmetry."""
import os

import numpy as np
import pytest

from xcsb.planewave.crystal import Crystal, Pseudo
from xcsb.planewave.functionals import SmearedFunctional, functional
from xcsb.planewave.kernels import DensityFilter, PointGradient, SmearedGradient
from xcsb.planewave.mixing import local_thomas_fermi
from xcsb.planewave.solver import System, scf

UPF = os.path.join(os.path.dirname(__file__), "..", "pseudo", "sg15-1.2", "Al_ONCV_PBE-1.2.upf")
needs_upf = pytest.mark.skipif(not os.path.exists(UPF), reason="the pseudopotential is not in the repository")
LAT = np.array([[4.0, 0, 0], [0.5, 4.5, 0], [0, 0.3, 5.0]])


def test_filter_and_smeared_gradient_against_direct_sums():
    from xchole.core.gaussian_filter import width
    c = Crystal(LAT, np.zeros((0, 3)), [], 3.0, symmetry=False)
    rng, x = np.random.default_rng(0), np.stack(np.meshgrid(*[np.arange(n) / n for n in c.shape], indexing="ij")).reshape(3, -1)
    rho = np.exp(2.5 * np.cos(2 * np.pi * x[0]) + np.sin(2 * np.pi * (x[1] + x[2])) - 4.0)                       # 4e-4 ... 0.6
    a, (H, _) = width(rho), DensityFilter(c).forward(rho, first=True)
    m = np.stack(np.meshgrid(*[np.fft.fftfreq(n, 1 / n) for n in c.shape], indexing="ij")).reshape(3, -1)
    m = m[:, np.all(2 * np.abs(m) < np.array(c.shape)[:, None], axis=0)]
    q = (m.T @ c.B).T
    q2, back = (q * q).sum(0), np.exp(-2j * np.pi * (m.T @ x))
    for j in rng.integers(0, c.n, 4):
        s = (np.exp(-q2[:, None] / (4 * (a[j] + a)[None])) * back) @ rho / c.n * np.exp(2j * np.pi * (m.T @ x[:, j]))
        ref = [-(q[i] * q[k] * s).sum().real for i, k in DensityFilter.PAIRS] + [-(q[i] * s.imag).sum() for i in range(3)]
        assert np.allclose(H[:, j], ref, rtol=0, atol=1e-5 * np.abs(H).max())
    G = SmearedGradient(5.0)
    b = np.concatenate([[0.0], np.geomspace(1e-4, 7e4, 60)])
    k2 = np.linspace(0, 25, 50)
    err = np.abs(G.u(b)[0].T @ G.v(k2) - np.exp(-k2[None] / (8 * np.maximum(b, 1e-300)[:, None])))
    assert err[(b > 0.05) & (b < 100)].max() < 1e-4 and err.max() < 0.05    # the lattice resolves widths above A0


def test_the_molecular_and_the_plane_wave_route_give_one_energy():
    """E_xc(SCH-SI) of two Gaussian orbitals in a box against xcHoleModelMeta's own Gaussian-basis route on an atom-centred grid."""
    from pyscf import dft, gto
    from xchole.sch_si import grid_numerics as GN
    from xchole.trainval.functional import get_adapter
    L, z = 12.0, 0.35
    mol = gto.M(atom="He 0 0 0", basis={"He": [[0, [z, 1.0]], [1, [z, 1.0]]]}, verbose=0)
    g = dft.gen_grid.Grids(mol)
    g.level = 4
    g.build(with_non0tab=True)
    ad, occ = get_adapter("SCH-SI"), np.array([1.0, 0.5, 0.0, 0.0])                                         # AO order s, px, py, pz
    ref = GN.numerics("cpu", mol, g).xc_energy_and_matrix(ad.scf_model(ad.point("SCH-SI")).e_grad, 2 * np.diag(occ), True)[0]
    s = System(Crystal(L * np.eye(3), np.zeros((0, 3)), [], 10.0, symmetry=False), {}, lambda c: functional("SCH-SI", c), nbnd=2)
    o = s.k[0]
    f = np.exp(-o.kin / (2 * z))
    c = np.stack([f + 0j, f * o.iq[0]])
    o.c = c / np.linalg.norm(c, axis=1)[:, None]
    e = s.evaluate(occ[None, None, :2])[0]["xc"]
    assert abs(e - ref) < 1.5e-4, (e, ref)        # the quadrature of the atom-centred route (its filter: 2e-5 in H)


@pytest.mark.parametrize("name,nspin", [("r2SCAN", 2), ("SCH-SI", 1), ("SCH-SI", 2)])
def test_hamiltonian_is_the_derivative_of_the_energy(name, nspin):
    """E_xc + E_H + the kinetic energy of three orbitals per spin at two k-points along random directions."""
    cell = Crystal(LAT, np.zeros((0, 3)), [], 3.0, kmesh=(2, 1, 1), symmetry=False)
    s = System(cell, {}, lambda c: functional(name, c), nspin=nspin, nbnd=3, seed=1)
    s.G.dtype = np.complex128                                                                # the default of the smeared part is single precision
    f = np.array([[[1.0, 0.8, 0.3]] * nspin] * len(cell.kpoints)) * cell.kweights[:, None, None]
    if nspin == 2:
        f[:, 1] *= 0.6
    _, _, pots = s.evaluate(f)
    rng, d, slope = np.random.default_rng(2), [], 0.0
    for o in s.k:
        d.append((rng.normal(size=o.c.shape) + 1j * rng.normal(size=o.c.shape)) * np.abs(o.c))
        p = pots[o.spin]
        slope += 2 / nspin * 2 * (f[o.ik, o.spin][:, None] * (d[-1].conj() * s.apply(o, o.c, dict(p, u=s.G.u(p["a"])[0]))).real).sum()
    c0, e = [o.c for o in s.k], {}
    for h in (-2, -1, 1, 2):
        for o, c, x in zip(s.k, c0, d):
            o.c = c + 1e-3 * h * x
        e[h] = s.evaluate(f)[0]["total"]
    fd = (8 * (e[1] - e[-1]) - (e[2] - e[-2])) / 12e-3
    assert abs(fd - slope) < 1e-6 * abs(slope), (fd, slope)


def test_the_compressed_operator_is_hermitian_and_exact_on_its_bands():
    cell, rng = Crystal(LAT, np.zeros((0, 3)), [], 3.0, kmesh=(2, 1, 1), symmetry=False), np.random.default_rng(3)
    s = System(cell, {}, lambda c: functional("SCH-SI", c), nbnd=3, seed=1, expansion=np.complex128)
    s.G.dtype = np.complex128
    p = s.evaluate(np.ones((len(s.k), 1, 3)) * cell.kweights[:, None, None])[2][0]
    p, o = dict(p, u=s.G.u(p["a"])[0]), s.k[1]
    phi = np.linalg.qr(o.c.T)[0].T
    (Hphi, H), x = s.hamiltonian(o, phi, p), rng.normal(size=(2, o.npw)) + 1j * rng.normal(size=(2, o.npw))
    full, Hx = s.apply(o, phi, p), H(x)
    assert max(np.abs(H(phi) - full).max(), np.abs(Hphi - full).max()) < 1e-12 * np.abs(full).max()
    assert abs(np.vdot(x[0], Hx[1]) - np.vdot(Hx[0], x[1])) < 1e-11 * abs(np.vdot(x[0], Hx[0]))


@pytest.mark.parametrize("dtype,tol", [(np.complex128, 1e-12), (np.complex64, 3e-6)])
def test_device_and_host_agree(dtype, tol):
    """Fields, energy and H psi of the same orbitals; the energy density part of the model runs on the host in both (r2SCAN)."""
    cp, out = pytest.importorskip("cupy"), []
    if not cp.cuda.is_available():                                                # cupy without a visible device raises when asked for their number
        pytest.skip("no visible GPU")
    from xcsb.planewave.device import host
    c0, a = None, None
    for xp in (np, cp):
        cell = Crystal(LAT, np.zeros((0, 3)), [], 5.0, kmesh=(2, 1, 1), symmetry=False, xp=xp)
        s = System(cell, {}, lambda c: functional("r2SCAN", c), nbnd=5, seed=1)
        s.G = SmearedGradient(np.sqrt(10.0) * 1.0001, xp, dtype)                                   # the smeared operator with a given width
        a = xp.asarray(np.exp(np.random.default_rng(5).normal(size=cell.n)))
        c0 = c0 or [host(o.c) for o in s.k]
        for o, c in zip(s.k, c0):
            o.c, o.v = xp.asarray(c), xp.asarray(s.G.v(2 * host(o.kin)))
        s.xc.width = lambda rho: a
        f = s.fields(np.ones((len(s.k), 1, 5)) * cell.kweights[:, None, None])[0]
        pot = dict(V=f["rho"], vp=f["p"], vt=f["t"], u=s.G.u(a)[0])
        out.append([host(f[k]) for k in ("p", "t", "dp", "dt")] + [host(s.apply(o, o.c, pot)) for o in s.k])
    for x, y in zip(*out):
        assert np.abs(x - y).max() < tol * np.abs(x).max()


def test_the_thomas_fermi_step():
    """q^2/(q^2 + k^2) in the uniform gas (x = r as the density vanishes); the constant of r is kept."""
    c, rng = Crystal(LAT, np.zeros((0, 3)), [], 3.0, symmetry=False), np.random.default_rng(4)
    r = c.to_r(c.sphere * c.to_q(rng.normal(size=c.n)))
    for rho in (0.03, 1e-12):
        k2 = 4 * (3 * rho / np.pi) ** (1 / 3)
        ref = c.to_r(c.to_q(r) * np.where(c.q2 > 1e-12, c.q2 / np.maximum(c.q2 + k2, 1e-12), 1.0))
        assert np.abs(local_thomas_fermi(c, np.full(c.n, rho), r) - ref).max() < 1e-10 * np.abs(r).max()


class SmearedToy(SmearedFunctional):
    """A functional of every smeared ingredient, defined here only."""

    def energy(self, spins, Hn):
        w, out, e, n = self.cell.w * 2 / len(spins), [], 0.0, Hn.shape[1]
        for r, g, t, lap, H in spins:
            e += w * (-0.9 * r ** (4 / 3) + 0.05 * t - 0.01 * (g * g).sum(0) + 0.002 * lap * r + 0.001 * (H * H).sum(0)).sum()
            out.append((-1.2 * r ** (1 / 3) + 0.002 * lap, -0.02 * g, 0.05 + 0 * r, 0.002 * r, 0.002 * H))
        return float(e + self.cell.w * 1e-3 * (Hn ** 2).sum()), out, 2e-3 * Hn


class PointToy:
    """The same with the point gradient: a kinetic, a gradient and a local term."""
    kernel = PointGradient

    def __init__(self, cell):
        self.cell = cell

    def width(self, rho):
        return self.cell.xp.ones_like(rho)

    def __call__(self, spins):
        w, x = self.cell.w * 2 / len(spins), [(s["rho"], s["p"], s["t"]) for s in spins]
        e = sum(w * (-0.9 * r ** (4 / 3) + 0.05 * t + 0.01 * (p * p).sum(0)).sum() for r, p, t in x)
        return float(e), [(-1.2 * r ** (1 / 3), 0.02 * p, 0.05 + 0 * t) for r, p, t in x]


@needs_upf
@pytest.mark.parametrize("make", [SmearedToy, PointToy])
def test_a_new_functional_needs_no_change_of_the_package(make):
    test_hamiltonian_is_the_derivative_of_the_energy(make, 2)
    cell = Crystal(0.5 * 7.65 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), [[0, 0, 0]], ["Al"], 6.0, (2, 2, 2))
    s = System(cell, {"Al": Pseudo(UPF)}, make, sigma=0.01)
    r = scf(s, tol=1e-5, log=lambda *_: None)
    assert r["status"] == "converged" and r["full_residual"] < 1e-5
    if make is SmearedToy:                                                                   # the fitted kernel against the general one
        e, new = r["energies"]["xc"], System(cell, {"Al": Pseudo(UPF)}, make, sigma=0.01)
        assert s.G.rank < new.G.rank
        for o, x in zip(new.k, s.k):
            o.c = x.c
        assert abs(new.evaluate(r["occupations"])[0]["xc"] - e) < 1e-7


def test_an_unknown_functional_is_refused():
    with pytest.raises(KeyError, match="r2SCAN"):
        functional("SCH-S1", None)


@needs_upf
def test_symmetry_and_self_consistency():
    """fcc Al at a small cutoff: the irreducible k-points give the energy of the full mesh."""
    e = []
    for sym in (True, False):
        cell = Crystal(0.5 * 7.65 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), [[0, 0, 0]], ["Al"], 6.0, (2, 2, 2), symmetry=sym)
        assert (len(cell.ops), len(cell.kpoints)) == ((48, 3) if sym else (1, 8))
        r = scf(System(cell, {"Al": Pseudo(UPF)}, lambda c: functional("PBE", c), sigma=0.01), tol=1e-5, log=lambda *_: None)
        assert r["status"] == "converged"
        e.append(r["energies"]["total"])
    assert abs(e[0] - e[1]) < 1e-7


@needs_upf
@pytest.mark.parametrize("name", ["PBE", "SCH-SI"])
def test_the_symmetry_average_is_the_sum_over_the_full_mesh(name):
    """A slab with vacuum, orbitals of a local potential: rho, p and t of the irreducible k-points against the full mesh, and t >= |p|^2/(8 rho)."""
    from xcsb.bench import structures as st
    x, out = st.fcc111_slab("Al", 7.65, 1, 14.0), []
    for sym in (True, False):
        cell = Crystal(x.lattice, x.frac, ["Al"], 6.0, (2, 2, 1), symmetry=sym)
        s = System(cell, {"Al": Pseudo(UPF)}, lambda c: functional(name, c))
        eps = np.array([[s.solve(o, dict(V=s.v_loc, vp=None), 1e-8, 40, 7)[0]] for o in s.k])
        f = s.fields(s.occupations(eps)[0])[0]
        assert (f["t"] - (f["p"] ** 2).sum(0) / (8 * f["rho"])).min() > -1e-14
        out.append((cell.shape, f["rho"], f["p"], f["t"]))
    assert out[0][0] == out[1][0]
    for a, b in zip(out[0][1:], out[1][1:]):
        assert np.abs(a - b).max() < 1e-6 * np.abs(b).max()


@needs_upf
def test_the_stored_reference_case():
    import json

    from planewave_reference import case
    ref = json.load(open(os.path.join(os.path.dirname(__file__), "data", "planewave_reference.json")))["cases"]
    for r in ref:
        if r["functional"] == "PBE":
            continue
        new = case(r["functional"])
        assert abs(new["energies_ha"]["xc"] - r["energies_ha"]["xc"]) < 1e-6
        assert np.allclose(new["h_psi_real"], r["h_psi_real"], rtol=0, atol=1e-5) and np.allclose(new["h_psi_imag"], r["h_psi_imag"], rtol=0, atol=1e-5)
