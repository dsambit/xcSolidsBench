"""Self-consistent Kohn-Sham states in plane waves for a functional of (rho, p, t) (functionals.py).

The energy is a function of the orbital coefficients on the FFT grid, and H is its exact derivative (tests/test_planewave.py):

    H psi = [-lap/2 + V_nl + V(r)] psi + sum_c [v_p,c G_c psi + G_c^+ (v_p,c psi)] + (1/2) sum_c G_c^+ (v_t G_c psi),

G_c the functional's (smeared) gradient with the width a(r); V holds the local pseudopotential, the Hartree potential and v_rho. For a point
functional the bracket is the usual -div(v_grad psi) + ... - (1/2) div(v_tau grad psi).

Within one step the gradient part of H is compressed on the current bands (System.compressed).

Self-consistency mixes the potential (V, v_p, v_t, ln a) by Anderson's method; the model is only ever evaluated on densities of orbitals, so rho >= 0
and tau >= tau_W hold and the energy of every step is the functional's energy of its orbitals (an upper bound to the converged one)."""
from __future__ import annotations

import time

import numpy as np

from . import device
from .crystal import harmonics
from .device import host
from .mixing import local_thomas_fermi

BATCH_GB = 6.0             # memory of one batch of bands


class Orbitals:
    """The plane waves of one k-point: symbols of the operators that are diagonal in q, projectors, coefficients c (spin, band, q)."""

    def __init__(self, sys, k, nbnd, rng):
        cell, xp = sys.cell, sys.cell.xp
        kq = k @ cell.B
        r = np.sqrt(2 * cell.ecut)
        lim = [int((r + np.linalg.norm(kq)) * np.linalg.norm(a) / (2 * np.pi)) + 1 for a in cell.A]
        m = np.stack(np.meshgrid(*[np.arange(-i, i + 1) for i in lim], indexing="ij")).reshape(3, -1).T
        q = m @ cell.B + kq
        on = 0.5 * (q * q).sum(1) <= cell.ecut
        m, q = m[on], q[on]
        q2 = (q * q).sum(1)
        N = cell.shape
        mm = np.mod(m, N)
        self.index = xp.asarray((mm[:, 0] * N[1] + mm[:, 1]) * N[2] + mm[:, 2])
        self.kin, self.iq, self.v = xp.asarray(0.5 * q2), xp.asarray(1j * q.T), xp.asarray(sys.G.v(q2))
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
        self.D, self.npw, self.m = xp.asarray(full), len(q), m
        c = (rng.normal(size=(sys.nspin, nbnd, len(q))) + 1j * rng.normal(size=(sys.nspin, nbnd, len(q)))) / (1 + q2) ** 2
        self.c = xp.stack([orthonormal(xp.asarray(x), xp) for x in c])


def orthonormal(c, xp):
    for _ in range(2):
        L = xp.linalg.cholesky(c @ c.conj().T)
        c = xp.linalg.solve(L, c)
    return c


class System:
    """A crystal, its pseudopotentials and a functional: pseudos {element: Pseudo}; make(cell) -> the functional (functionals.py). kernel: a gradient kernel
    fitted in another run, for energies that are to be compared at the same basis (an energy curve, for example); None: scf fits it after the first step,
    if the functional's kernel can be fitted. moments: the starting moment of every atom (Bohr magnetons; nspin 2)."""

    def __init__(self, cell, pseudos, make, sigma=0.005, nspin=1, nbnd=None, seed=0, kernel=None, moments=None):
        xp = cell.xp
        self.cell, self.pseudos, self.nspin, self.sigma = cell, pseudos, nspin, sigma
        self.xc = make(cell)
        self.G = kernel or self.xc.kernel(np.sqrt(2 * cell.ecut) * 1.0001, xp)
        self.fit = kernel is None and hasattr(self.G, "fitted")
        z = [pseudos[e].z for e in cell.elements]
        self.hamiltonian = self.compressed if self.G.compress else lambda o, c, pot: lambda x: self.apply(o, x, pot)
        self.nel, self.e_ion = sum(z), cell.ewald(z) if z else 0.0
        self.nbnd = nbnd or max(int(0.6 * self.nel + 0.5), int(0.5 * self.nel + 0.5) + 4)                            # as Quantum ESPRESSO, metals
        self.applied = 0                                                                                 # H applications, counted per band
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
        rng = np.random.default_rng(seed)
        self.k = [Orbitals(self, k, self.nbnd, rng) for k in cell.kpoints]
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
        f = xp.zeros(c.shape[:-1] + (self.cell.n,), complex)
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

    def smeared(self, o, c, i, us):
        """[G_i psi (band, n)] with each of the factor sets us (u, or u and du/da), from one set of transforms: along a2 and a3 an FFT of the planes of the
        first index that the sphere fills, along a1 the sum over planes and terms in one loop."""
        xp, N, K = self.cell.xp, self.cell.shape, len(self.planes)
        F = device.scatter(xp, o.iq[i] * c, o.v, o.plane_index, K * N[1] * N[2], self.G.dtype).reshape(-1, len(c), K, N[1], N[2])
        F = device.fft(xp, "ifftn", F, N[1:]).reshape(F.shape[:3] + (-1,))
        F *= float(N[1] * N[2] / np.sqrt(self.cell.volume))
        return device.synthesis(xp, F, [u.astype(F.real.dtype) for u in us], self.E.astype(F.dtype), self.planes)

    def smeared_adjoint(self, o, f, i, u):
        """G_i^+ f."""
        xp, N, K = self.cell.xp, self.cell.shape, len(self.planes)
        F = device.fft(xp, "fftn", device.analysis(xp, f, u.astype(f.real.dtype), self.E.astype(f.dtype), self.planes).reshape(-1, len(f), K, N[1], N[2]), N[1:])
        return -o.iq[i] * device.gather(xp, F.reshape(F.shape[:2] + (-1,)), o.v, o.plane_index) * (np.sqrt(self.cell.volume) / self.cell.n)

    def local(self, o, c, V):
        """(-lap/2 + V_nl + V) c."""
        out = o.kin * c
        self.applied += len(c)
        if len(o.beta):
            out = out + ((c @ o.beta.conj().T) @ o.D.T) @ o.beta
        for sl in self._batches(len(c)):
            out[sl] += self._to_q(o, V * self._to_r(o, c[sl]))
        return out

    def smeared_operator(self, o, c, pot):
        """W c, the part of H with the (smeared) gradients: v_p . G + G^+ . v_p + (1/2) G^+ v_t G."""
        out = self.cell.xp.zeros_like(c)
        for sl in self._batches(len(c)):
            psi = self._to_r(o, c[sl])
            loc = self.cell.xp.zeros_like(psi)
            for i in range(3):
                g, = self.smeared(o, c[sl], i, [pot["u"]])
                out[sl] += self.smeared_adjoint(o, device.flux(self.cell.xp, psi, g, pot["vp"][i], pot["vt"], loc), i, pot["u"])
            out[sl] += self._to_q(o, loc)
        return out

    def apply(self, o, c, pot):
        """H c, the full operator; pot = dict(V, vp, vt, u) (vp None: no gradient part)."""
        out = self.local(o, c, pot["V"])
        return out if pot["vp"] is None else out + self.smeared_operator(o, c, pot)

    def compressed(self, o, c, pot):
        """x -> H x with W replaced by its two-sided projection on the orthonormal bands Phi (the argument c),
            W ~ X Phi^+ + Phi X^+ - Phi M Phi^+,   X = W Phi,  M = Phi^+ X:
        hermitian, and exact on Phi whatever the sign of W (the form X M^-1 X^+ of exact exchange needs a definite M). W is applied once; an
        eigenstate that Phi contains at self-consistency is an eigenstate of the full H (scf reports the residual with the full H)."""
        if pot["vp"] is None:
            return lambda x: self.apply(o, x, pot)
        X = self.smeared_operator(o, c, pot)
        M = X @ c.conj().T                                                                  # (i, j): <Phi_j|W|Phi_i>, bands are rows
        Y = X - 0.25 * (M + M.conj().T) @ c
        ch, Yh = c.conj().T, Y.conj().T
        return lambda x: self.local(o, x, pot["V"]) + (x @ ch) @ Y + (x @ Yh) @ c

    def kernel_weights(self, f, sp):
        """(A, B) of a gradient kernel's `fitted`: the widths weighted with the density, the wave numbers with sum f q^2 |c|^2, both with a floor of 1e-7
        of the largest weight, so that no width or wave number is left out."""
        xp, A, w = self.cell.xp, 0.0, []
        for x in sp:
            u, r = self.G.u(x["a"])[0], x["rho"]
            A = A + host((u * (r + 1e-7 * r.max())) @ u.T)
        for o, fk in zip(self.k, f):
            w.append(sum((xp.asarray(fk[s])[:, None] * xp.abs(o.c[s]) ** 2).sum(0) for s in range(self.nspin)) * 2 * o.kin)
        floor = 1e-7 * max(float(x.max()) for x in w)
        return A, sum(host((o.v * (x + floor)) @ o.v.T) for o, x in zip(self.k, w))

    def use_kernel(self, G):
        """Replaces the gradient kernel."""
        self.G, self.fit = G, False
        for o in self.k:
            o.v = self.cell.xp.asarray(G.v(2 * host(o.kin)))

    # -- orbitals -> densities, energy, potential
    def fields(self, f):
        """Per spin the functional's inputs (functionals.py); f (k, spin, band) occupations in [0, 1] with the k weights."""
        cell, xp, out = self.cell, self.cell.xp, []
        for s in range(self.nspin):
            rho = xp.zeros(cell.n)
            for o, fk in zip(self.k, f):
                for sl in self._batches(self.nbnd):
                    rho += (xp.asarray(fk[s][sl])[:, None] * xp.abs(self._to_r(o, o.c[s][sl])) ** 2).sum(0)
            rho = xp.maximum(cell.symmetrize(rho), 0.0)                                                            # round-off of the average
            a = self.xc.width(rho)
            u, du = self.G.u(a)
            p, t, dp, dt = xp.zeros((3, cell.n)), xp.zeros(cell.n), xp.zeros((3, cell.n)), xp.zeros(cell.n)
            for o, fk in zip(self.k, f):
                for sl in self._batches(self.nbnd):
                    w = xp.asarray(fk[s][sl])
                    if float(w.max()) < 1e-14:
                        continue
                    psi = self._to_r(o, o.c[s][sl])
                    for i in range(3):
                        g, g1 = self.smeared(o, o.c[s][sl], i, [u, du])
                        device.density_sums(xp, psi, g, g1, w, p[i], t, dp[i], dt)
            sym = cell.symmetrize
            out.append(dict(rho=rho, p=sym(p, True), t=sym(t), dp=sym(dp, True), dt=sym(dt), a=a))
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
        e["one"] = 0.0
        for o, fk in zip(self.k, f):
            for s in range(self.nspin):
                w, c = xp.asarray(fk[s]), o.c[s]
                b = c @ o.beta.conj().T
                e["one"] += g * float((w * ((xp.abs(c) ** 2 * o.kin).sum(1) + ((b @ o.D.T) * b.conj()).real.sum(1))).sum())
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
    def solve(self, o, s, pot, tol, steps, nocc):
        """Block Davidson for the lowest bands of H at one k-point: up to `steps` expansions, until the residuals of the first nocc states are below tol."""
        xp, nb = self.cell.xp, self.nbnd
        V = o.c[s]
        H = self.hamiltonian(o, V, pot)
        HV = H(V)
        for it in range(steps + 1):
            h = V.conj() @ HV.T
            e, U = xp.linalg.eigh(0.5 * (h + h.conj().T))
            C, HC = U[:, :nb].T @ V, U[:, :nb].T @ HV
            R = HC - e[:nb, None] * C
            r = xp.sqrt((xp.abs(R) ** 2).sum(1))
            if it == steps or float(r[:nocc].max()) < tol:
                break
            if len(V) + nb > 4 * nb:
                V, HV = C, HC
            on = xp.flatnonzero(r > 0.3 * tol)
            x = o.kin / (1.5 * (xp.abs(C[on]) ** 2 * o.kin).sum(1)[:, None])
            y = 27 + x * (18 + x * (12 + 8 * x))
            W = R[on] / r[on][:, None] * y / (y + 16 * x ** 4)
            for _ in range(2):
                W = W - (W @ V.conj().T) @ V
                W = W / xp.sqrt((xp.abs(W) ** 2).sum(1))[:, None]
            lam, Q = xp.linalg.eigh(W.conj() @ W.T)
            keep = lam > 1e-10
            W = (Q[:, keep] / xp.sqrt(lam[keep])).T @ W
            W = W - (W @ V.conj().T) @ V
            V, HV = xp.concatenate([V, W]), xp.concatenate([HV, H(W)])
        o.c[s] = C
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
    Converged: the residual of the potential (Anderson.norm, Ha) below tol. Returns a dict with the history and the final fields."""
    cell, xp = sys.cell, sys.cell.xp
    t0, hist = time.time(), []
    V = sys.start()
    pots = [dict(V=v, vp=None, vt=None, u=None) for v in V]
    mix, x, res, old, status, last = Anderson(sys, beta, depth), None, 1.0, None, "not converged", None
    nocc = np.full((len(sys.k), sys.nspin), min(sys.nbnd, int(np.ceil(sys.nel / 2)) + 2))           # states that must converge; later the occupied ones
    for it in range(maxiter + 1):
        t1, n0 = sys.now(), sys.applied
        out = [[sys.solve(o, s, pots[s], min(1e-2, max(0.01 * res, 0.1 * tol)), 12 if it == 0 else 6, nocc[i, s])
                for s in range(sys.nspin)] for i, o in enumerate(sys.k)]
        eps = np.array([[e for e, _, _ in o] for o in out])
        f, mu, ts = sys.occupations(eps)
        nocc = np.maximum((f > 1e-8 * sys.cell.kweights[:, None, None]).sum(2), 1)
        t2 = sys.now()
        E, sp, new = sys.evaluate(f, ts)
        t3 = sys.now()
        rho = sp[0]["rho"] + sp[-1]["rho"]
        y, w = mix.pack(new), mix.weight(sp)
        h = dict(iter=it, energy=E["total"], fermi=float(mu), davidson=max(n for o in out for _, _, n in o), band_residual=max(r for o in out for _, r, _ in o),
                 seconds=t3 - t1, seconds_eigen=t2 - t1, seconds_fields=t3 - t2 - sys.seconds_xc, seconds_xc=sys.seconds_xc,
                 applied=sys.applied - n0, v_min=float(new[0]["V"].min() * 1), nel=cell.w * float(rho.sum()))
        if old is not None:
            h["dN"] = cell.w * float(xp.abs(rho - old).sum())
        if x is None:
            x = y.copy()                                    # the start has a V only: its difference is damped like every other one
            x[:, 0] = V
        r = y - x
        res = h["residual"] = mix.norm(r, w)
        h["residual_shares"] = mix.shares(r, w, rho)
        last = r
        x = x if res < tol else mix.step(x, r, w, rho)
        hist.append(h)
        log(f"{it:3d}  E {E['total']:.9f} Ha  residual {res:.2e} Ha  dN {h.get('dN', np.nan):.1e}  bands {h['band_residual']:.0e}"
            f" ({h['davidson']})  {h['applied']} H, {h['seconds']:.2f} s (eigen {h['seconds_eigen']:.2f}, fields {h['seconds_fields']:.2f}, xc {h['seconds_xc']:.2f})")
        if not np.isfinite(E["total"]):
            status = "not finite"
            break
        if res < tol:
            status = "converged"
            break
        if sys.fit:                                         # after the first step; the kernel is then fixed
            sys.use_kernel(sys.G.fitted(*sys.kernel_weights(f, sp)))
        old, pots = rho, mix.unpack(x)
    full = 0.0                                                             # the residual of the occupied states with the uncompressed H
    for o, e, n in zip(sys.k, eps, nocc):
        for s in range(sys.nspin):
            R = sys.apply(o, o.c[s], pots[s]) - xp.asarray(e[s])[:, None] * o.c[s]
            full = max(full, float(xp.sqrt((xp.abs(R[:n[s]]) ** 2).sum(1)).max()))
    return dict(status=status, iterations=it, pots=pots, kernel=sys.G, full_residual=full, energies=E, history=hist, seconds=time.time() - t0, fields=sp, potential=new, residual=last,
                eigenvalues=eps, occupations=f)
