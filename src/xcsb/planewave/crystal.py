"""Cell, FFT grid, symmetry, k-points, Ewald sum and norm-conserving pseudopotentials (Hartree units; lattice rows a_i in bohr, positions and
points as fractional row vectors x, r = x A; reciprocal rows b_i, q = m B with integers m)."""
from __future__ import annotations

import re

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.special import erf, erfc, spherical_jn

from . import device
from .parallel import One


# ------------------------------------------------------------------------------------------------------------ pseudopotential
class Pseudo:
    """A norm-conserving UPF 2 file: local part, projectors, atomic density, as radial Fourier transforms (energies in Ha)."""
    R_LOC = 10.0            # the radial integrals of the local part end here (it is -Z/r beyond)

    def __init__(self, path):
        txt = open(path, errors="replace").read()

        def data(tag):
            return np.array(re.search(rf"<{tag}\b[^>]*>(.*?)</{tag}>", txt, re.S).group(1).split(), dtype=float)

        def attr(tag, name):
            return re.search(rf'{name}\s*=\s*"\s*([^"]*?)\s*"', re.search(rf"<{tag}\b([^>]*)>", txt, re.S).group(1)).group(1)
        self.z = float(attr("PP_HEADER", "z_valence"))
        n = int(attr("PP_HEADER", "number_of_proj"))
        r = data("PP_R")
        self.D = 0.5 * data("PP_DIJ").reshape(n, n)
        self.l = [int(attr(rf"PP_BETA\.{i + 1}", "angular_momentum")) for i in range(n)]
        self._beta = [(r, data(rf"PP_BETA\.{i + 1}")) for i in range(n)]
        self._rho, self._tables = (r, data("PP_RHOATOM")), {}
        m = 2 * ((int(np.searchsorted(r, self.R_LOC)) + 1) // 2) + 1
        self._loc = (r[:m], 0.5 * data("PP_LOCAL")[:m])

    def _table(self, name, f, qmax):
        """The spline of a radial transform, tabulated once (again when a larger |q| is asked for)."""
        if self._tables.get(name, (0.0,))[0] < qmax:
            q = np.arange(0.0, 1.1 * qmax + 0.05, 0.01)
            self._tables[name] = (q[-1], CubicSpline(q, np.array([f(x) for x in q])))
        return self._tables[name][1]

    def local(self, q):
        """int V_loc e^(-iqr) dr at |q| (array); at q = 0 the part without the Coulomb divergence."""
        r, v = self._loc
        s = r * (r * v + self.z * erf(r))
        t = self._table("local", lambda x: 4 * np.pi * simpson(s * np.sinc(x * r / np.pi), x=r), q.max())
        q2 = np.where(q > 0, q * q, 1.0)
        zero = 4 * np.pi * simpson(r * (r * v + self.z), x=r)
        return np.where(q > 0, t(q) - 4 * np.pi * self.z * np.exp(-q * q / 4) / q2, zero)

    def density(self, q):
        r, d = self._rho
        return self._table("density", lambda x: simpson(d * np.sinc(x * r / np.pi), x=r), q.max())(q)

    def projector(self, i, q):
        """4 pi int r^2 beta_i(r) j_l(qr) dr."""
        r, b = self._beta[i]
        return self._table(i, lambda x: 4 * np.pi * simpson(r * b * spherical_jn(self.l[i], x * r), x=r), q.max())(q)


def harmonics(l, q):
    """Real spherical harmonics (2 l + 1, n) at the vectors q (n, 3); 0 at q = 0 for l > 0."""
    n = np.linalg.norm(q, axis=1)
    x, y, z = (q / np.where(n > 0, n, 1.0)[:, None]).T
    if l == 0:
        return np.full((1, len(q)), np.sqrt(1 / (4 * np.pi)))
    if l == 1:
        return np.sqrt(3 / (4 * np.pi)) * np.array([x, y, z])
    if l == 2:
        return np.sqrt(15 / (4 * np.pi)) * np.array([x * y, y * z, z * x, 0.5 * (x * x - y * y), (2 * z * z - x * x - y * y) / np.sqrt(12)])
    if l == 3:
        return np.sqrt(105 / (4 * np.pi)) * np.array([x * y * z, 0.5 * z * (x * x - y * y), x * (x * x - 3 * y * y) / np.sqrt(24),
                                                      y * (3 * x * x - y * y) / np.sqrt(24), x * (5 * z * z - n / np.where(n > 0, n, 1)) / np.sqrt(40),
                                                      y * (5 * z * z - n / np.where(n > 0, n, 1)) / np.sqrt(40),
                                                      z * (5 * z * z - 3 * n / np.where(n > 0, n, 1)) / np.sqrt(60)])
    raise ValueError(f"l = {l}")


# --------------------------------------------------------------------------------------------------------------------- crystal
def _fft_size(n):
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


class Crystal:
    """Grid and symmetry of a cell: ecut (Ha) of the orbitals, density sphere |q|^2/2 <= 4 ecut (the density of the orbitals lies in it).
    kinds: one label per atom where atoms of one element are not equivalent (sublattices with different moments); the symmetry keeps them apart.
    comm: the processes that share the calculation (parallel.py); every one of them holds all fields on the grid."""

    def __init__(self, lattice, frac, elements, ecut, kmesh=(1, 1, 1), xp=np, symmetry=True, kinds=None, comm=One()):
        self.comm = comm
        self.kinds = list(elements if kinds is None else kinds)
        self.A, self.x, self.elements, self.ecut, self.xp = np.asarray(lattice, float), np.asarray(frac, float), list(elements), float(ecut), xp
        self.B, self.volume = 2 * np.pi * np.linalg.inv(self.A).T, abs(np.linalg.det(self.A))
        qmax = 2 * np.sqrt(2 * self.ecut)
        self.ops = comm.first(lambda: self._symmetry() if symmetry else [(np.eye(3, dtype=int), np.zeros(3))])
        self.shape = comm.first(lambda: self._grid([2 * int(qmax * np.linalg.norm(a) / (2 * np.pi)) + 1 for a in self.A]))
        self.n = int(np.prod(self.shape))
        self.w = self.volume / self.n
        f = [np.fft.fftfreq(n, 1.0 / n) for n in self.shape]
        f[2] = np.abs(f[2][:self.shape[2] // 2 + 1])                                                       # the half space of a real field
        m = np.stack(np.meshgrid(*f, indexing="ij")).reshape(3, -1)
        self.m, q = m.astype(int), m.T @ self.B
        self.half = (self.shape[0], self.shape[1], self.shape[2] // 2 + 1)
        self.q, self.q2 = xp.asarray(q.T), xp.asarray((q * q).sum(1))
        nyquist = np.any([2 * np.abs(m[c]) == self.shape[c] for c in range(3)], axis=0)                # no real derivative there: left out
        self.inside = xp.asarray(~nyquist)
        self.sphere = xp.asarray((q * q).sum(1) <= 8 * self.ecut * (1 + 1e-12)) & self.inside
        self._maps = None
        self.kpoints, self.kweights = comm.first(lambda: self._kpoints(kmesh))

    # -- fields (real, (..., n)) and their coefficients (..., half space), f = sum_q f(q) exp(iqr)
    def to_q(self, f):
        return device.fft(self.xp, "rfftn", f.reshape(f.shape[:-1] + self.shape), self.shape).reshape(f.shape[:-1] + (int(np.prod(self.half)),)) / self.n

    def to_r(self, c):
        return device.fft(self.xp, "irfftn", c.reshape(c.shape[:-1] + self.half), self.shape).reshape(c.shape[:-1] + (self.n,)) * self.n

    def grad(self, f):
        return self.to_r(1j * self.q * (self.inside * self.to_q(f))[None])

    def div(self, f):
        """The divergence; -div is the transpose of grad."""
        return self.to_r((1j * self.q * self.inside * self.to_q(f)).sum(0))

    # -- symmetry: x -> x W + t
    def _symmetry(self):
        g = self.A @ self.A.T
        W = np.array(np.meshgrid(*[[-1, 0, 1]] * 9, indexing="ij")).reshape(9, -1).T.reshape(-1, 3, 3)
        W = W[np.abs(W @ g @ W.transpose(0, 2, 1) - g).max((1, 2)) < 1e-6 * np.abs(g).max()]
        ops, el = [], np.array(self.kinds)
        for w in W:
            y = self.x @ w
            for b in np.flatnonzero(el == el[0]):
                t = self.x[b] - y[0]
                d = y[:, None] + t - self.x[None]
                if np.all(((np.abs(d - np.round(d)).max(2) < 1e-6) & (el[:, None] == el[None])).any(1)):
                    ops.append((w, t - np.floor(t + 1e-9)))
        return ops

    def _grid(self, least):
        """The smallest FFT sizes >= least for which every operation maps the grid onto itself."""
        out = [0, 0, 0]
        for a in range(3):
            same = [b for b in range(3) if b == a or any(W[a, b] or W[b, a] for W, _ in self.ops)]                    # axes that are mixed: one size
            n = _fft_size(max(least[b] for b in same))
            shifts = np.array([t[b] for _, t in self.ops for b in same])
            while np.abs(shifts * n - np.rint(shifts * n)).max() > 1e-5 * n:
                n = _fft_size(n + 1)
                if n > 4 * max(least):
                    raise ValueError("a translation of the space group does not fit any FFT grid: move the origin to a symmetry centre")
            out[a] = n
        return tuple(out)

    def symmetrize(self, f, vector=False):
        """The average of a scalar (n,) or a vector field (3, n) over the space group, point by point on the grid: inequalities between the fields
        that are convex (t >= |p|^2/(8 rho)) survive it. The fields need not be band-limited (p and t are not)."""
        if len(self.ops) == 1:
            return f
        xp = self.xp
        if self._maps is None:
            N, self._maps = np.array(self.shape)[:, None], []
            x = np.stack(np.unravel_index(np.arange(self.n), self.shape)) / N
            for W, t in self.ops:
                i = np.mod(np.rint((W.T @ x + t[:, None]) * N).astype(int), N)
                self._maps.append((xp.asarray((i[0] * N[1] + i[1]) * N[2] + i[2]), xp.asarray(np.linalg.inv(self.A) @ W @ self.A)))
        out = 0
        for i, R in self._maps:
            out = out + (R @ f[:, i] if vector else f[i])                                                  # f(rR + t) R^T
        return out / len(self.ops)

    def _kpoints(self, mesh):
        mesh = np.array(mesh)
        k = np.stack(np.meshgrid(*[np.arange(n) for n in mesh], indexing="ij")).reshape(3, -1).T
        index = {tuple(v): i for i, v in enumerate(k)}
        seen, pts, wts = np.zeros(len(k), bool), [], []
        for i, v in enumerate(k):
            if seen[i]:
                continue
            orbit = set()
            for W, _ in self.ops:
                y = (v / mesh) @ W.T * mesh
                if np.abs(y - np.rint(y)).max() > 1e-6:
                    raise ValueError(f"k mesh {tuple(mesh)}: not invariant under the symmetry of the cell")
                orbit |= {index[tuple(np.mod(s * np.rint(y).astype(int), mesh))] for s in (1, -1)}
            seen[list(orbit)] = True
            x = v / mesh
            pts.append(x - np.round(x - 1e-9))
            wts.append(len(orbit) / len(k))
        return np.array(pts), np.array(wts)

    # -- the ions
    def structure_factor(self, el, weights=None):
        """sum_a w_a exp(-iq.R_a) over the atoms of an element on the half space; w_a = 1 without weights (one number per atom)."""
        return sum((1.0 if weights is None else weights[a]) * np.exp(-2j * np.pi * (self.x[a] @ self.m)) for a in range(len(self.x)) if self.elements[a] == el)

    def ewald(self, charges):
        """The energy of the point charges in a uniform compensating background."""
        z, R = np.array(charges, float), self.x @ self.A
        eta = 2.8 / self.volume ** (1 / 3)                                    # exp(-eta^2 r^2)

        def points(L, rmax):
            m = [int(rmax * np.linalg.norm(b) / (2 * np.pi)) + 2 for b in 2 * np.pi * np.linalg.inv(L).T]
            return np.stack(np.meshgrid(*[np.arange(-i, i + 1) for i in m], indexing="ij")).reshape(3, -1).T @ L
        T, G = points(self.A, 7.0 / eta), points(self.B, 14.0 * eta)
        G = G[(G * G).sum(1) > 1e-12]
        g2 = (G * G).sum(1)
        S = np.exp(-1j * G @ R.T) @ z
        e = 2 * np.pi / self.volume * float((np.exp(-g2 / (4 * eta ** 2)) / g2 * np.abs(S) ** 2).sum())
        for a in range(len(z)):
            for b in range(len(z)):
                d = np.linalg.norm(R[a] - R[b] + T, axis=1)
                d = d[d > 1e-8]
                e += 0.5 * z[a] * z[b] * float((erfc(eta * d) / d).sum())
        return e - eta / np.sqrt(np.pi) * float((z * z).sum()) - np.pi * z.sum() ** 2 / (2 * self.volume * eta ** 2)
