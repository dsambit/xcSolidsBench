"""Self-consistent Kohn-Sham states in plane waves for a functional of (rho, p, t) (functionals.py).

The energy is a function of the orbital coefficients on the FFT grid, and H is its exact derivative (tests/test_planewave.py):

    H psi = [-lap/2 + V_nl + V(r)] psi + sum_c [v_p,c G_c psi + G_c^+ (v_p,c psi)] + (1/2) sum_c G_c^+ (v_t G_c psi),

G_c the functional's (smeared) gradient with the width a(r); V holds the local pseudopotential, the Hartree potential and v_rho. For a point
functional the bracket is the usual -div(v_grad psi) + ... - (1/2) div(v_tau grad psi).

Within one step the gradient part of H is compressed on the current bands (System.hamiltonian).

Self-consistency mixes the potential (V, v_p, v_t, ln a) by Anderson's method; the model is only ever evaluated on densities of orbitals, so rho >= 0
and tau >= tau_W hold and the energy of every step is the functional's energy of its orbitals (an upper bound to the converged one).

Several processes (parallel.py) share the (k, spin) states among groups, and the ranks of a group share each state: all vectors, each rank a part of the plane waves,
for the linear algebra; its own vectors, all plane waves, for the FFTs. The fields on the grid are summed over all and held by all."""
from __future__ import annotations

import copy
import time

import numpy as np

from . import device
from .crystal import harmonics
from .device import host
from .mixing import local_thomas_fermi
from .parallel import One, process_grid, share

BATCH_GB = 6.0             # memory of one batch of bands


def sphere(cell, k):
    """(m, q) of the plane waves of a k-point. A wave on the surface of the sphere belongs to it for every rounding, together with its images by symmetry."""
    kq = k @ cell.B
    r = np.sqrt(2 * cell.ecut)
    lim = [int((r + np.linalg.norm(kq)) * np.linalg.norm(a) / (2 * np.pi)) + 1 for a in cell.A]
    m = np.stack(np.meshgrid(*[np.arange(-i, i + 1) for i in lim], indexing="ij")).reshape(3, -1).T
    q = m @ cell.B + kq
    on = 0.5 * (q * q).sum(1) <= cell.ecut * (1 + 1e-10)
    return m[on], q[on]


class Orbitals:
    """The orbitals of one k-point (number ik) and spin: coefficients c (band, own plane waves), and the symbols of the operators that are diagonal in q; kin, beta
    for the own plane waves (`own`), the others for all of them."""

    def __init__(self, sys, ik):
        cell, xp = sys.cell, sys.cell.xp
        m, q = sys.bands.first(lambda: sphere(cell, cell.kpoints[ik]))
        self.ik, self.npw, self.m, self.own = ik, len(q), m, sys.bands.part(len(q))
        self.q2, N = (q * q).sum(1), cell.shape
        mm = np.mod(m, N)
        self.index = xp.asarray((mm[:, 0] * N[1] + mm[:, 1]) * N[2] + mm[:, 2])
        self.iq, self.v = xp.asarray(1j * q.T), xp.asarray(sys.G.v(self.q2))
        q, q2 = q[self.own], self.q2[self.own]
        self.kin = xp.asarray(0.5 * q2)
        beta, D = [], []
        for el, ps in sys.pseudos.items():
            f = [ps.projector(i, np.sqrt(q2)) for i in range(len(ps.l))]
            for a in range(len(cell.x)):
                if cell.elements[a] != el:
                    continue
                ph = np.exp(-1j * (q @ (cell.x[a] @ cell.A)))                     # e^(-i(k + G).R)
                rows = [(i, mu, f[i] * y * ph / np.sqrt(cell.volume)) for i, l in enumerate(ps.l) for mu, y in enumerate(harmonics(l, q))]
                beta += [b for _, _, b in rows]
                D.append(np.array([[ps.D[i, j] * (ps.l[i] == ps.l[j] and mu == nu) for j, nu, _ in rows] for i, mu, _ in rows]))
        self.beta = xp.asarray(np.array(beta)) if beta else xp.zeros((0, len(q)), complex)
        n = np.cumsum([0] + [len(d) for d in D])
        full = np.zeros((n[-1], n[-1]))
        for d, i in zip(D, n):
            full[i:i + len(d), i:i + len(d)] = d
        self.D = xp.asarray(full)

    def start(self, sys, spin, seed):
        """These symbols with random orbitals of a spin, the same for every number of processes."""
        o, xp, c = copy.copy(self), sys.cell.xp, []
        for n in range(sys.nbnd):
            rng = np.random.default_rng((seed, self.ik, spin, n))
            c.append(((rng.normal(size=self.npw) + 1j * rng.normal(size=self.npw)) / (1 + self.q2) ** 2)[self.own])
        o.spin, o.c = spin, orthonormal(xp.asarray(np.array(c)), xp, sys.bands)
        return o


def orthonormal(c, xp, comm=One()):
    for _ in range(2):
        L = xp.linalg.cholesky(comm.total(c @ c.conj().T))
        c = xp.linalg.solve(L, c)
    return c


class System:
    """A crystal, its pseudopotentials and a functional: pseudos {element: Pseudo}; make(cell) -> the functional (functionals.py). kernel: a gradient kernel
    fitted in another run, for energies that are to be compared at the same basis (an energy curve, for example); None: scf fits it after the first step,
    if the functional's kernel can be fitted. moments: the starting moment of every atom (Bohr magnetons; nspin 2).
    grid: (groups, ranks per group) of the cell's processes, parallel.process_grid by default. expansion: the precision of the Davidson expansion
    block and of H on it (solve), by default that of the gradient kernel.

    k: the Orbitals of this process's group."""

    def __init__(self, cell, pseudos, make, sigma=0.005, nspin=1, nbnd=None, seed=0, kernel=None, moments=None, grid=None, expansion=None):
        xp = cell.xp
        self.cell, self.pseudos, self.nspin, self.sigma = cell, pseudos, nspin, sigma
        self.xc = make(cell)
        self.G = cell.comm.agree(kernel or self.xc.kernel(np.sqrt(2 * cell.ecut) * 1.0001, xp))
        self.fit = kernel is None and hasattr(self.G, "fitted")
        z = [pseudos[e].z for e in cell.elements]
        self.expansion = expansion or self.G.dtype
        self.nel, self.e_ion = sum(z), cell.ewald(z) if z else 0.0
        self.nbnd = nbnd or max(int(0.6 * self.nel + 0.5), int(0.5 * self.nel + 0.5) + 4)                            # as Quantum ESPRESSO, metals
        self.applied, self.k = 0, []                                                                     # H applications, counted per band
        q, S = np.sqrt(host(cell.q2)), {e: cell.structure_factor(e) for e in pseudos}
        on = host(cell.sphere)
        loc = sum(np.where(on, ps.local(np.where(on, q, 0.0)), 0) * S[e] for e, ps in pseudos.items()) / cell.volume if pseudos else 0 * q
        self.v_loc = cell.to_r(xp.asarray(loc + 0j))

        def atoms(weights=None):                                                                         # the superposed atomic densities
            return cell.to_r(xp.asarray(sum(np.where(on, ps.density(np.where(on, q, 0.0)), 0) * cell.structure_factor(e, weights) for e, ps in pseudos.items())
                                        / cell.volume + 0j))
        if moments is not None and (nspin != 2 or any(abs(m) > n for m, n in zip(moments, z))):
            raise ValueError(f"starting moments {moments}: two spins are needed, and no more than the atom's valence electrons")
        self.rho_atoms = atoms() if pseudos else None
        self.m_atoms = atoms([m / n for m, n in zip(moments, z)]) if moments else None
        states = [(i, spin) for i in range(len(cell.kpoints)) for spin in range(nspin)]
        self.grid = cell.comm.first(lambda: tuple(grid or process_grid(cell.comm.size, len(states))))
        if self.grid[0] * self.grid[1] != cell.comm.size or self.grid[0] > len(states):
            raise ValueError(f"{cell.comm.size} processes as {self.grid[0]} groups of {self.grid[1]} for {len(states)} states")
        group = cell.comm.rank // self.grid[1]
        self.bands, self.npw, points = cell.comm.split(group), cell.comm.first(lambda: [len(sphere(cell, k)[0]) for k in cell.kpoints]), {}
        for i, spin in (states[j] for j in share([self.npw[i] for i, _ in states], self.grid[0])[group]):
            points[i] = points.get(i) or Orbitals(self, i)
            self.k.append(points[i].start(self, spin, seed))
        N, R = cell.shape, max(int(np.abs(o.m[:, 0]).max()) for o in self.k)                              # the planes of the first index in any sphere
        self.planes = np.arange(-R, R + 1) % N[0]
        self.E = xp.asarray(np.exp(2j * np.pi * np.outer(np.arange(N[0]), np.arange(-R, R + 1)) / N[0]))
        for o in self.k:
            o.plane_index = xp.asarray((((o.m[:, 0] + R) * N[1] + o.m[:, 1] % N[1]) * N[2] + o.m[:, 2] % N[2]).astype(np.int32))
        device.use_pool(xp)

    def now(self):
        return device.now(self.cell.xp)

    # -- transforms of orbitals: coefficients (..., q) <-> values (..., n), psi = Omega^(-1/2) sum_q c exp(iqr)
    def _to_r(self, o, c):
        xp, N = self.cell.xp, self.cell.shape
        f = xp.zeros(c.shape[:-1] + (self.cell.n,), c.dtype)
        f[..., o.index] = c
        return device.fft(xp, "ifftn", f.reshape(c.shape[:-1] + N), N).reshape(f.shape) * (self.cell.n / np.sqrt(self.cell.volume))

    def _to_q(self, o, f):
        xp, N = self.cell.xp, self.cell.shape
        g = device.fft(xp, "fftn", f.reshape(f.shape[:-1] + N), N).reshape(f.shape)
        return g[..., o.index] * (np.sqrt(self.cell.volume) / self.cell.n)

    def _batches(self, nb):
        N = self.cell.shape
        b = max(1, int(BATCH_GB * 1e9 / (np.dtype(self.G.dtype).itemsize * (2 * self.G.rank * len(self.planes) * N[1] * N[2] + 10 * self.cell.n))))
        return [slice(i, min(i + b, nb)) for i in range(0, nb, b)]

    def smeared(self, o, c, i, us, dtype=None):
        """[G_i psi (band, n)] with each of the factor sets us (u, or u and du/da), from one set of transforms: along a2 and a3 an FFT of the planes of the
        first index that the sphere fills, along a1 the sum over planes and terms in one loop."""
        xp, N, K = self.cell.xp, self.cell.shape, len(self.planes)
        F = device.scatter(xp, o.iq[i] * c, o.v, o.plane_index, K * N[1] * N[2], dtype or self.G.dtype).reshape(-1, len(c), K, N[1], N[2])
        F = device.fft(xp, "ifftn", F, N[1:]).reshape(F.shape[:3] + (-1,))
        F *= float(N[1] * N[2] / np.sqrt(self.cell.volume))
        return device.synthesis(xp, F, [u.astype(F.real.dtype) for u in us], self.E.astype(F.dtype), self.planes)

    def smeared_adjoint(self, o, f, i, u, dtype):
        """G_i^+ f."""
        xp, N, K = self.cell.xp, self.cell.shape, len(self.planes)
        F = device.fft(xp, "fftn", device.analysis(xp, f, u.astype(f.real.dtype), self.E.astype(f.dtype), self.planes).reshape(-1, len(f), K, N[1], N[2]), N[1:])
        return -o.iq[i].astype(dtype) * device.gather(xp, F.reshape(F.shape[:2] + (-1,)), o.v, o.plane_index, dtype) * float(np.sqrt(self.cell.volume) / self.cell.n)

    def multiply(self, o, y, V=None, pot=None):
        """V y + W y for whole vectors y (vector, all plane waves), in the precision of y: W, the part of H with the (smeared) gradients, is
        v_p . G + G^+ . v_p + (1/2) G^+ v_t G with pot = dict(vp, vt, u); its fields have the kernel's precision, or that of y if it is lower."""
        xp, out = self.cell.xp, self.cell.xp.empty_like(y)
        dtype = self.G.dtype if y.dtype == np.complex128 else y.dtype
        V = None if V is None else V.astype(y.real.dtype)
        for sl in self._batches(len(y)):
            psi, back = self._to_r(o, y[sl]), 0
            loc = xp.zeros_like(psi) if V is None else V * psi
            for i in range(3 if pot else 0):
                g, = self.smeared(o, y[sl], i, [pot["u"]], dtype)
                back = back + self.smeared_adjoint(o, device.flux(xp, psi, g, pot["vp"][i], pot["vt"], loc), i, pot["u"], y.dtype)
            out[sl] = back + self._to_q(o, loc)
        return out

    def apply(self, o, c, pot):
        """H c, the full operator, for vectors c (vector, own plane waves); pot = dict(V, vp, vt, u) (vp None: no gradient part)."""
        self.applied += len(c)
        out = o.kin * c + (self.bands.total(c @ o.beta.conj().T) @ o.D.T) @ o.beta
        return out + self.bands.collect(self.multiply(o, self.bands.deal(c, o.npw), pot["V"], None if pot["vp"] is None else pot), len(c))

    def hamiltonian(self, o, c, pot):
        """(H c, x -> H x) for the orthonormal bands c = Phi. The second one takes and returns double precision; inside, all but the kinetic energy has the precision
        `expansion`. For a kernel with `compress` it has W replaced by its two-sided projection on Phi,
            W ~ X Phi^+ + Phi X^+ - Phi M Phi^+,   X = W Phi,  M = Phi^+ X:
        hermitian, and exact on Phi whatever the sign of W (the form X M^-1 X^+ of exact exchange needs a definite M). W is applied once; an
        eigenstate that Phi contains at self-consistency is an eigenstate of the full H (scf reports the residual with the full H)."""
        xp, comm, low = self.cell.xp, self.bands, self.expansion
        left, right = [o.beta], [o.D.T @ o.beta]                                         # sum_j |right_j><left_j|: all that is a projection
        if pot["vp"] is None or not self.G.compress:
            Hc, W = self.apply(o, c, pot), None if pot["vp"] is None else pot
        else:
            X = comm.collect(self.multiply(o, comm.deal(c, o.npw), pot=pot).astype(self.G.dtype), len(c))
            Hc, W = self.apply(o, c, dict(V=pot["V"], vp=None)) + X, None
            M = comm.total(X @ c.conj().T)                                                  # (i, j): <Phi_j|W|Phi_i>, bands are rows
            Y = X - 0.25 * (M + M.conj().T) @ c
            left, right = left + [c, Y], right + [Y, c]
        left, right = xp.concatenate(left).astype(low).conj().T, xp.concatenate(right).astype(low)

        def H(x):
            self.applied += len(x)
            z = x.astype(low)
            return o.kin * x + comm.total(z @ left) @ right + comm.collect(self.multiply(o, comm.deal(z, o.npw), pot["V"], W), len(x))
        return Hc, H

    def kernel_weights(self, f, sp):
        """(A, B) of a gradient kernel's `fitted`: the widths weighted with the density, the wave numbers with sum f q^2 |c|^2, both with a floor of 1e-7
        of the largest weight, so that no width or wave number is left out."""
        xp, A, comm = self.cell.xp, 0.0, self.cell.comm
        for x in sp:
            u, r = self.G.u(x["a"])[0], x["rho"]
            A = A + host((u * (r + 1e-7 * r.max())) @ u.T)
        w = [(xp.asarray(f[o.ik, o.spin])[:, None] * xp.abs(o.c) ** 2).sum(0) * 2 * o.kin for o in self.k]
        floor = 1e-7 * comm.largest(max(float(x.max()) for x in w))
        B = comm.total(sum(host((o.v[:, o.own] * (x + floor)) @ o.v[:, o.own].T) for o, x in zip(self.k, w)))
        return A, B

    def use_kernel(self, G):
        """Replaces the gradient kernel."""
        self.G, self.fit = G, False
        for o in self.k:
            o.v = self.cell.xp.asarray(G.v(o.q2))

    # -- orbitals -> densities, energy, potential
    def fields(self, f):
        """Per spin the functional's inputs (functionals.py); f (k, spin, band) occupations in [0, 1] with the k weights."""
        cell, xp, out = self.cell, self.cell.xp, []
        for s in range(self.nspin):
            states = []
            for o in self.k:
                if o.spin == s:
                    n = 1 + max(np.flatnonzero(f[o.ik, s] > 1e-14), default=0)                                     # the bands above are empty
                    states.append((o, xp.asarray(f[o.ik, s, :n][self.bands.own]), self.bands.deal(o.c[:n], o.npw)))
            rho = xp.zeros(cell.n)
            for o, w, c in states:
                for sl in self._batches(len(c)):
                    rho += (w[sl][:, None] * xp.abs(self._to_r(o, c[sl])) ** 2).sum(0)
            rho = xp.maximum(cell.symmetrize(cell.comm.total(rho)), 0.0)                                           # round-off of the average
            a = self.xc.width(rho)
            u, du = self.G.u(a)
            F = xp.zeros((8, cell.n))                                                                              # p, t and their derivatives in a
            for o, w, c in states:
                for sl in self._batches(len(c)):
                    psi = self._to_r(o, c[sl])
                    for i in range(3):
                        g, g1 = self.smeared(o, c[sl], i, [u, du])
                        device.density_sums(xp, psi, g, g1, w[sl], F[i], F[3], F[4 + i], F[7])
            F, sym = cell.comm.total(F), cell.symmetrize
            out.append(dict(rho=rho, p=sym(F[:3], True), t=sym(F[3]), dp=sym(F[4:7], True), dt=sym(F[7]), a=a))
        return out

    def start(self):
        """(spin, n) the potential of the superposed atomic densities with local exchange, -(6 rho_s/pi)^(1/3) for spin s, on the density sphere like every mixed V
        (Anderson.pack). The atoms' starting moments enter as a share m/z of each atom's density."""
        xp, c = self.cell.xp, self.cell
        m = 0.0 if self.m_atoms is None else self.m_atoms
        V = self.v_loc + self.hartree(self.rho_atoms)
        return xp.stack([c.to_r(c.sphere * c.to_q(V - (3 * xp.maximum(self.rho_atoms + s * m, 0.0) / np.pi) ** (1 / 3))) for s in (1, -1)[:self.nspin]])

    def hartree(self, rho):
        c, xp = self.cell, self.cell.xp
        return c.to_r(xp.where(c.sphere & (c.q2 > 1e-12), 4 * np.pi / xp.maximum(c.q2, 1e-12), 0.0) * c.to_q(rho))

    def evaluate(self, f, entropy=0.0):
        """(energies, fields, potentials per spin) of the current orbitals."""
        cell, xp, g = self.cell, self.cell.xp, 2 / self.nspin
        sp = self.fields(f)
        rho = sp[0]["rho"] + sp[-1]["rho"]
        vh = self.hartree(rho)
        t = self.now()
        exc, vs = self.xc(sp)
        device.use_pool(self.cell.xp)
        self.seconds_xc = self.now() - t
        e = dict(xc=exc, hartree=0.5 * cell.w * float((rho * vh).sum()), local=cell.w * float((rho * self.v_loc).sum()), ion=self.e_ion,
                 smearing=entropy)
        one = np.zeros(1)
        for o in self.k:
            w, b = xp.asarray(f[o.ik, o.spin]), self.bands.total(o.c @ o.beta.conj().T)
            nonlocal_part = float((w * ((b @ o.D.T) * b.conj()).real.sum(1)).sum()) if self.bands.rank == 0 else 0.0
            one += g * (float((w * (xp.abs(o.c) ** 2 * o.kin).sum(1)).sum()) + nonlocal_part)
        e["one"] = float(cell.comm.total(one)[0])
        e["total"] = sum(e.values())
        return e, sp, [dict(V=self.v_loc + vh + vr, vp=vp, vt=vt, a=x["a"]) for x, (vr, vp, vt) in zip(sp, vs)]

    def occupations(self, eps):
        """(f (k, spin, band) times the k weights, mu, -T S) for Gaussian smearing; eps (k, spin, band)."""
        from scipy.optimize import brentq
        from scipy.special import erfc
        w, g = self.cell.kweights[:, None, None], 2 / self.nspin
        N = lambda mu: g * (w * 0.5 * erfc((eps - mu) / self.sigma)).sum() - self.nel                                   # noqa: E731
        mu = brentq(N, eps.min() - 1, eps.max() + 1, xtol=1e-14)
        x = (eps - mu) / self.sigma
        return w * 0.5 * erfc(x), mu, -g * self.sigma * float((w * 0.5 * np.exp(-x * x)).sum()) / np.sqrt(np.pi)

    # -- eigenstates
    def solve(self, o, pot, tol, steps, nocc):
        """Block Davidson for the lowest bands of H of one state: up to `steps` expansions, until the residuals of the first nocc bands are below tol. H of the
        current bands is computed in double precision at the start; an expansion block is a correction, and H acts on it in the precision `expansion`.
        h = V^+ H V is built block by block, its coupling of old and new vectors from H of the old ones."""
        xp, nb, comm = self.cell.xp, self.nbnd, self.bands
        dot = lambda a, b: comm.total(a.conj() @ b.T)                                                                  # noqa: E731
        eigh = lambda h: comm.first(lambda: tuple(xp.linalg.eigh(0.5 * (h + h.conj().T))))                             # noqa: E731
        V = o.c
        HV, H = self.hamiltonian(o, V, pot)
        h = dot(V, HV)
        for it in range(steps + 1):
            e, U = eigh(h)
            C, HC = U[:, :nb].T @ V, U[:, :nb].T @ HV
            R = HC - e[:nb, None] * C
            r, kin = comm.same(comm.total(xp.stack([(xp.abs(R) ** 2).sum(1), (xp.abs(C) ** 2 * o.kin).sum(1)])))         # r decides below
            r = xp.sqrt(r)
            if it == steps or float(r[:nocc].max()) < tol:
                break
            if len(V) + nb > 4 * nb:
                V, HV, h = C, HC, xp.diag(e[:nb]).astype(complex)
            on = xp.flatnonzero(r > 0.3 * tol)
            x = o.kin / (1.5 * kin[on][:, None])
            y = 27 + x * (18 + x * (12 + 8 * x))
            W = R[on] / r[on][:, None] * y / (y + 16 * x ** 4)
            for _ in range(2):
                W = W - dot(V, W).T @ V
                W = W / xp.sqrt(comm.total((xp.abs(W) ** 2).sum(1)))[:, None]
            lam, Q = eigh(dot(W, W))
            keep = lam > 1e-10
            W = (Q[:, keep] / xp.sqrt(lam[keep])).T @ W
            W = W - dot(V, W).T @ V
            HW, x = H(W), dot(HV, W)
            h = xp.concatenate([xp.concatenate([h, x], 1), xp.concatenate([x.conj().T, dot(W, HW)], 1)])
            V, HV = xp.concatenate([V, W]), xp.concatenate([HV, HW])
        o.c = C
        return host(e[:nb]), float(r[:nocc].max()), it


class Anderson:
    """Mixing of the potential fields per spin. Inner product: int rho [dV^2 + k^2 |dv_p|^2 + k^4 dv_t^2 + W_LNA dln(a)^2], k the local Fermi wave
    number (each term the square of an energy); the step of V is screened by a local Thomas-Fermi gas (mixing.py)."""
    W_LNA = 0.01

    def __init__(self, sys, beta, depth):
        self.sys, self.beta, self.depth, self.X, self.R = sys, beta, depth, [], []

    def pack(self, pots):
        xp, c = self.sys.cell.xp, self.sys.cell                 # V on the density sphere: two orbitals never couple through a shorter wave
        return xp.stack([xp.concatenate([c.to_r(c.sphere * c.to_q(p["V"]))[None], p["vp"], p["vt"][None], xp.log(p["a"])[None]]) for p in pots])           # (spin, 6, n)

    def unpack(self, x):
        out = []
        for y in x:
            a = self.sys.cell.xp.exp(y[5])
            out.append(dict(V=y[0], vp=y[1:4], vt=y[4], a=a, u=self.sys.G.u(a)[0]))
        return out

    def weight(self, spins):
        xp, out = self.sys.cell.xp, []
        for s in spins:
            k2 = (6 * np.pi ** 2 * s["rho"]) ** (2 / 3)
            out.append(self.sys.cell.w * s["rho"] * xp.stack([1 + 0 * k2, k2, k2, k2, k2 * k2, self.W_LNA + 0 * k2]))
        return xp.stack(out)

    def norm(self, r, w):
        """The density-weighted root mean square of the residual (Ha)."""
        return float(np.sqrt(float((w * r * r).sum()) / float(w[:, 0].sum())))

    def shares(self, r, w, rho):
        """The shares of the squared norm of V, v_p, v_t, ln a, and of the region rho < 1e-3 (vacuum)."""
        d = w * r * r
        s = d.sum((0, 2))
        s = host(self.sys.cell.xp.stack([s[0], s[1:4].sum(), s[4], s[5], (d.sum((0, 1)) * (rho < 1e-3)).sum()])) / float(s.sum())
        return dict(zip(("V", "vp", "vt", "lna", "vacuum"), s.tolist()))

    def step(self, x, r, w, rho):
        self.X, self.R = (self.X + [x])[-self.depth - 1:], (self.R + [r])[-self.depth - 1:]
        n = len(self.X) - 1
        x, r = x.copy(), r.copy()
        if n:
            dR = [r - y for y in self.R[:-1]]
            M = np.array([[float((w * a * b).sum()) for b in dR] for a in dR])
            d = np.sqrt(np.diag(M))
            g = np.linalg.lstsq(M / d / d[:, None], np.array([float((w * a * r).sum()) for a in dR]) / d, rcond=1e-10)[0] / d
            for c, X, R in zip(g, self.X[:-1], self.R[:-1]):
                x, r = x - c * (self.X[-1] - X), r - c * (self.R[-1] - R)
        up = r[:, 0].mean(0)                                                       # the screening acts on the spins' common part of V
        r[:, 0] += local_thomas_fermi(self.sys.cell, rho, up) - up
        return x + self.beta * r


def scf(sys, tol=1e-6, maxiter=60, beta=0.8, depth=8, log=print):
    """Cold start: System.start, the potential of superposed atomic densities with local exchange, one diagonalization, then the functional itself.
    Converged: the residual of the potential (Anderson.norm, Ha) below tol. Returns a dict with the history and the final fields. Every process evaluates the
    functional on the same density; rank 0 mixes and decides."""
    cell, xp, comm = sys.cell, sys.cell.xp, sys.cell.comm
    t0, hist = time.time(), []
    V = sys.start()
    pots = [dict(V=v, vp=None, vt=None, u=None) for v in V]
    mix, x, res, old, status, last = Anderson(sys, beta, depth), None, 1.0, None, "not converged", None
    nocc = np.full((len(cell.kpoints), sys.nspin), min(sys.nbnd, int(np.ceil(sys.nel / 2)) + 2))           # states that must converge; later the occupied ones
    for it in range(maxiter + 1):
        t1, n0 = sys.now(), sys.applied
        eps, worst, most = np.zeros((len(cell.kpoints), sys.nspin, sys.nbnd)), 0.0, 0
        for o in sys.k:
            e, r, n = sys.solve(o, pots[o.spin], min(1e-2, max(0.01 * res, 0.1 * tol)), 12 if it == 0 else 6, nocc[o.ik, o.spin])
            eps[o.ik, o.spin], worst, most = e if sys.bands.rank == 0 else 0.0, max(worst, r), max(most, n)
        eps, worst, most = comm.total(eps), comm.largest(worst), comm.largest(most)
        eps, f, mu, ts = comm.first(lambda: (eps,) + sys.occupations(eps))                                 # f decides which bands are dealt and must converge
        nocc = np.maximum((f > 1e-8 * sys.cell.kweights[:, None, None]).sum(2), 1)
        t2 = sys.now()
        E, sp, new = sys.evaluate(f, ts)
        t3 = sys.now()
        rho = sp[0]["rho"] + sp[-1]["rho"]
        y, w = mix.pack(new), mix.weight(sp)
        h = dict(iter=it, energy=E["total"], fermi=float(mu), davidson=most, band_residual=worst,
                 seconds=t3 - t1, seconds_eigen=t2 - t1, seconds_fields=t3 - t2 - sys.seconds_xc, seconds_xc=sys.seconds_xc,
                 applied=int(comm.total(np.array([(sys.applied - n0) / sys.bands.size]))[0] + 0.5), v_min=float(new[0]["V"].min() * 1), nel=cell.w * float(rho.sum()))
        if old is not None:
            h["dN"] = cell.w * float(xp.abs(rho - old).sum())
        if x is None:
            x = y.copy()                                    # the start has a V only: its difference is damped like every other one
            x[:, 0] = V
        r = y - x
        res, finite = comm.first(lambda: (mix.norm(r, w), np.isfinite(E["total"])))
        h["residual"] = res
        h["residual_shares"] = mix.shares(r, w, rho)
        last = r
        x = x if res < tol else comm.first(lambda: mix.step(x, r, w, rho))
        h["seconds_mixing"] = sys.now() - t3
        h["seconds_bands"], h["bytes_bands"] = sys.bands.spent()
        h["seconds_world"], h["bytes_world"] = comm.spent()
        hist.append(h)
        log(f"{it:3d}  E {E['total']:.9f} Ha  residual {res:.2e} Ha  dN {h.get('dN', np.nan):.1e}  bands {h['band_residual']:.0e}"
            f" ({h['davidson']})  {h['applied']} H, {h['seconds']:.2f} s (eigen {h['seconds_eigen']:.2f}, fields {h['seconds_fields']:.2f}, xc {h['seconds_xc']:.2f})"
            + (f"  exchanges {h['seconds_bands']:.2f} + {h['seconds_world']:.2f} s" if comm.size > 1 else ""))
        if not finite:
            status = "not finite"
            break
        if res < tol:
            status = "converged"
            break
        if sys.fit:                                         # after the first step; the kernel is then fixed
            sys.use_kernel(comm.agree(sys.G.fitted(*sys.kernel_weights(f, sp))))
        old, pots = rho, mix.unpack(x)
    full = 0.0                                                             # the residual of the occupied states with the uncompressed H
    for o in sys.k:
        R = sys.apply(o, o.c, pots[o.spin]) - xp.asarray(eps[o.ik, o.spin])[:, None] * o.c
        full = max(full, float(xp.sqrt(sys.bands.total((xp.abs(R[:nocc[o.ik, o.spin]]) ** 2).sum(1))).max()))
    full = comm.largest(full)
    return dict(status=status, iterations=it, pots=pots, kernel=sys.G, full_residual=full, energies=E, history=hist, seconds=time.time() - t0, fields=sp, potential=new, residual=last,
                eigenvalues=eps, occupations=f)
