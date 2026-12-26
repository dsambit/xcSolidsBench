"""Plain capped BR exchange with the point Laplacian replaced by a smeared one, and its exact potential on the FFT grid.

Form "avg" (functional_note.pdf, Eqs. 25, 26, 30, 31; lam = 0.10):

    L_s(r) = 2 [<rho_s>(r) - rho_s(r)] / w(r)^2,      w = lam n^(-1/3),   n = total density + N_FLOOR
    <f>(r) = int K f / int K,   K(r, r') = n(r')^(5/6) exp[-|r - r'|^2 (a(r) + a(r')) / (4 lam^2)],   a = n^(2/3)

Form "gauss" (second note, Eqs. 2.2-2.10; c = 3): the Laplacian acts on the Gaussian,

    L_s(r) = int [lap g_A](r - r') rho_s(r') d3r',   g_A(d) = (A/pi)^(3/2) exp(-A d^2),   A = (c/2) [q_s(r) + q_s(r')],
    q_s = h[(6 pi^2 (rho_s + 1e-8))^(2/3) + k_ref^2],   h(x) = x_c [1 - exp(-sum_{m=1..3} (x/x_c)^m / m)],   x_c = 100,

with k_ref^2 = (3 pi^2 0.003)^(2/3) and the interpolation between J = 12 fixed Chebyshev points in ln q as the definition.
Its smeared density (a normalization in that note) is not used: only the Laplacian of the BR formula is replaced.

Evaluation: in "avg" the Gaussian's dependence on a(r) and a(r') is interpolated on a ladder a_i = exp(i H) with C1 cubic convolution weights
p_i (four neighbours), so every term is a convolution with one Gaussian, done in reciprocal space (exact also where w is below
the grid spacing). In "avg" the interpolated kernel multiplies numerator and denominator alike: constants are averaged exactly.
The potential is the derivative of this discrete energy (reverse mode by hand). Collective over comm: ladder rungs are shared
among the ranks for the FFTs, reciprocal-space slices for the rung-by-rung products.
"""
import numpy as np
from scipy import fft as sfft

from xcsb.functional.becke_roussel import BeckeRoussel
from xcsb.host.evaluate import GridResult, density_stats, point_inputs

H, N_FLOOR, BETA = 0.30, 1e-8, 5.0 / 6.0
FORMS = {"BR-avg": ("avg", 0.10), "BR-gauss": ("gauss", (3.0, 3e-3)),       # par: lam;  (c, n_ref)
         "BR-gauss15": ("gauss", (1.3, 2e-5))}                             # tuned: uniform gas stable up to r_s = 15 (tune.py)


def _weights(t):
    """Cubic convolution (Catmull-Rom) weights of the neighbours -1, 0, 1, 2 at t in [0, 1), and d/dt."""
    return (np.stack([0.5 * (-t + 2 * t ** 2 - t ** 3), 0.5 * (2 - 5 * t ** 2 + 3 * t ** 3), 0.5 * (t + 4 * t ** 2 - 3 * t ** 3),
                      0.5 * (t ** 3 - t ** 2)]),
            np.stack([0.5 * (-1 + 4 * t - 3 * t ** 2), 0.5 * (-10 * t + 9 * t ** 2), 0.5 * (1 + 8 * t - 9 * t ** 2),
                      0.5 * (3 * t ** 2 - 2 * t)]))


class SmearedLaplacian:                                        # form "avg"
    def __init__(self, lattice, shape, lam, comm):
        self.shape, self.lam, self.comm = tuple(shape), lam, comm
        rec = 2 * np.pi * np.linalg.inv(np.asarray(lattice)).T
        f = [np.fft.fftfreq(n, 1.0 / n) for n in self.shape]
        nz = self.shape[2] // 2 + 1
        self.npts, self.nk = int(np.prod(self.shape)), self.shape[0] * self.shape[1] * nz
        size, rank = comm.Get_size(), comm.Get_rank()
        self.kb = [self.nk * r // size for r in range(size + 1)]
        i = np.unravel_index(np.arange(self.kb[rank], self.kb[rank + 1]), (self.shape[0], self.shape[1], nz))
        m = np.stack([f[0][i[0]], f[1][i[1]], i[2].astype(float)])
        # Nyquist planes: the mean of the Gaussians at +n/2 and -n/2 (two images), so that the operator is real and symmetric
        self.k2 = []
        for s in (1, -1):
            q = np.stack([np.where(2 * np.abs(m[c]) == self.shape[c], s * np.abs(m[c]), m[c]) for c in range(3)])
            self.k2.append(np.sum((q.T @ rec) ** 2, axis=1))

    def _nodes(self, rungs):
        return np.exp(np.asarray(rungs) * H)

    def _kernel(self, k2, a, b):
        s = (a + b) / (2 * self.lam ** 2)
        return (2 * np.pi / s) ** 1.5 * np.exp(-k2 / (2 * s))

    def _convolve(self, make, nc, rungs):
        """T_i^c = sum_j G_ij * S_j^c for all rungs: make(j) -> S_j (nc, N). Yields (i, T_i) on the rank that owns rung i."""
        comm, size, rank = self.comm, self.comm.Get_size(), self.comm.Get_rank()
        nr = len(rungs)
        own = [[q for q in range(nr) if q % size == r] for r in range(size)]
        mine = own[rank]
        F = np.empty((len(mine), nc, self.nk), complex)
        for l, q in enumerate(mine):
            F[l] = sfft.rfftn(make(rungs[q]).reshape((nc,) + self.shape), axes=(1, 2, 3)).reshape(nc, -1)
        got = comm.alltoall([F[:, :, self.kb[r]:self.kb[r + 1]].copy() for r in range(size)])
        nk = self.kb[rank + 1] - self.kb[rank]
        S = np.empty((nr, nc, nk), complex)
        for r in range(size):
            S[own[r]] = got[r]
        a = self._nodes(rungs)
        T = np.zeros_like(S)
        for i in range(nr):
            for j in range(i, nr):
                g = 0.5 * (self._kernel(self.k2[0], a[i], a[j]) + self._kernel(self.k2[1], a[i], a[j]))
                T[i] += g * S[j]
                if j != i:
                    T[j] += g * S[i]
        got = comm.alltoall([T[own[r]] for r in range(size)])
        for l, q in enumerate(mine):
            full = np.concatenate([got[r][l] for r in range(size)], axis=1)
            yield rungs[q], sfft.irfftn(full.reshape((nc, self.shape[0], self.shape[1], -1)), s=self.shape, axes=(1, 2, 3)).reshape(nc, -1)

    def _p(self, i):
        """p_i(a(r)) and dp_i/dn on the points where the rung is active (index, value, derivative)."""
        k = i - self.i0 + 1                                       # position among the four neighbours, 0..3
        idx = np.nonzero((k >= 0) & (k <= 3))[0]
        return idx, self.W[k[idx], idx], self.dW[k[idx], idx]

    def forward(self, rho):
        """L (2, N) on every rank from rho (2, N)."""
        comm = self.comm
        self.rho = rho
        self.n = rho.sum(0) + N_FLOOR
        self.a = self.n ** (2.0 / 3.0)
        t = np.log(self.a) / H
        self.i0 = np.floor(t).astype(int)
        self.W, dW = _weights(t - self.i0)
        self.dW = dW * 2.0 / (3.0 * H * self.n)                    # d/dn: t = (2/3) ln n / H
        self.rungs = [int(i) for i in np.unique(self.i0[None] + np.arange(-1, 3)[:, None])]
        self.nb = self.n ** BETA
        c = np.stack([np.ones(self.npts), rho[0], rho[1]])

        def make(j):
            idx, p, _ = self._p(j)
            S = np.zeros((3, self.npts))
            S[:, idx] = p * self.nb[idx] * c[:, idx]
            return S
        A, B = np.zeros((3, self.npts)), np.zeros((3, self.npts))  # sum p_i T_i and sum p_i' T_i
        for i, T in self._convolve(make, 3, self.rungs):
            idx, p, dp = self._p(i)
            A[:, idx] += p * T[:, idx]
            B[:, idx] += dp * T[:, idx]
        self.A, self.B = _sum(comm, A), _sum(comm, B)
        self.avg = self.A[1:] / self.A[0]
        return 2.0 * (self.avg - rho) * self.a / self.lam ** 2

    def backward(self, e_l):
        """d E / d rho_s (2, N) through L, per grid weight, from e_l = d e / d L_s (2, N)."""
        c2 = 2.0 / self.lam ** 2
        gN = e_l * c2 * self.a / self.A[0]
        g = np.concatenate([-np.sum(gN * self.avg, 0)[None], gN])
        dn = np.sum(e_l * c2 * (self.avg - self.rho), 0) * 2.0 * self.a / (3.0 * self.n) + np.sum(g * self.B, 0)

        def make(j):
            idx, p, _ = self._p(j)
            S = np.zeros((3, self.npts))
            S[:, idx] = p * g[:, idx]
            return S
        out = np.zeros((3, self.npts))                             # common (dn) part, then the two spin parts
        for j, U in self._convolve(make, 3, self.rungs):
            idx, p, dp = self._p(j)
            u = U[:, idx]
            out[0, idx] += (dp * self.nb[idx] + p * BETA * self.nb[idx] / self.n[idx]) * (u[0] + np.sum(self.rho[:, idx] * u[1:], 0))
            out[1:, idx] += p * self.nb[idx] * u[1:]
        out = _sum(self.comm, out)
        return out[1:] + out[0] + dn - e_l * c2 * self.a


class GaussLaplacian(SmearedLaplacian):                         # form "gauss"
    def __init__(self, lattice, shape, par, comm):
        super().__init__(lattice, shape, par[0], comm)          # lam holds c
        self.K_REF2 = (3 * np.pi ** 2 * par[1]) ** (2.0 / 3.0)

    def _kernel(self, k2, a, b):
        return -k2 * np.exp(-k2 / (2 * self.lam * (a + b)))

    J, X_C, K_REF2, EPS = 12, 100.0, (3 * np.pi ** 2 * 3e-3) ** (2.0 / 3.0), 1e-8

    def _nodes(self, rungs):
        lo, hi = np.log(self.K_REF2), np.log(self.X_C)
        x = -np.cos(np.pi * np.asarray(rungs) / (self.J - 1))
        return np.exp(lo + 0.5 * (x + 1) * (hi - lo))

    def _width(self, rho):
        """q_s and d q_s / d rho_s."""
        r = np.maximum(rho, 0.0) + self.EPS
        kf2 = (6 * np.pi ** 2 * r) ** (2.0 / 3.0)
        y = (kf2 + self.K_REF2) / self.X_C
        ex = np.exp(-(y + y ** 2 / 2 + y ** 3 / 3))
        return self.X_C * (1 - ex), ex * (1 + y + y ** 2) * 2.0 * kf2 / (3.0 * r)

    def _set(self, rho):
        q, dq = self._width(rho)
        J, lo, hi = self.J, np.log(self.K_REF2), np.log(self.X_C)
        x = 2 * (np.log(q) - lo) / (hi - lo) - 1
        T, dT = [np.ones_like(x), x], [np.zeros_like(x), np.ones_like(x)]
        for _ in range(2, J):
            dT.append(2 * T[-1] + 2 * x * dT[-1] - dT[-2])
            T.append(2 * x * T[-1] - T[-2])
        xj = -np.cos(np.pi * np.arange(J) / (J - 1))
        c = np.ones(J); c[[0, -1]] = 2.0
        M = 2.0 / (J - 1) * np.cos(np.arange(J)[:, None] * np.arccos(np.clip(xj, -1, 1))[None]) / c[:, None] / c[None]     # (k, j)
        self.P = M.T @ np.stack(T)
        self.dP = (M.T @ np.stack(dT)) * (2.0 / (hi - lo) * dq / q)
        self.rungs = list(range(J))

    def _p(self, i):
        return slice(None), self.P[i], self.dP[i]

    def _apply(self, f):
        """sum p_i G_ij * (p_j f) and sum p_i' G_ij * (p_j f)."""
        def make(j):
            idx, p, _ = self._p(j)
            S = np.zeros((1, self.npts))
            S[0, idx] = p * f[idx]
            return S
        A = np.zeros((2, self.npts))
        for i, T in self._convolve(make, 1, self.rungs):
            idx, p, dp = self._p(i)
            A[0, idx] += p * T[0, idx]
            A[1, idx] += dp * T[0, idx]
        return _sum(self.comm, A)

    def forward(self, rho):
        self.rho, self.same = rho, bool(np.array_equal(rho[0], rho[1]))
        L, self.B = np.empty_like(rho), np.empty_like(rho)
        for s in range(2):
            if s and self.same:
                L[1], self.B[1] = L[0], self.B[0]
                continue
            self._set(rho[s])
            L[s], self.B[s] = self._apply(rho[s])
        return L

    def backward(self, e_l):
        out = np.empty_like(e_l)
        for s in range(2):
            if s and self.same:
                out[1] = out[0]
                continue
            self._set(self.rho[s])
            U = self._apply(e_l[s])                             # the operator is symmetric
            out[s] = e_l[s] * self.B[s] + U[0] + self.rho[s] * U[1]
        return out


def _sum(comm, x):
    if comm.Get_size() == 1:
        return x
    from mpi4py import MPI
    y = np.empty_like(x)
    comm.Allreduce(x, y, op=MPI.SUM)
    return y


def operator(name, lattice, shape, comm, par=None):
    form, default = FORMS[name]
    return {"avg": SmearedLaplacian, "gauss": GaussLaplacian}[form](lattice, shape, par or default, comm)


def evaluate(grid, rho, tau, comm, name, par=None, op=None):
    """GridResult on the root (None elsewhere); the arrays are given on the root."""
    root = comm.Get_rank() == 0
    head = comm.bcast((grid.lattice, grid.shape) if root else None, root=0)
    op = op or operator(name, head[0], head[1], comm, par)
    r = np.ascontiguousarray(rho.reshape(2, -1)) if root else np.empty((2, op.npts))
    if comm.Get_size() > 1:
        comm.Bcast(r, root=0)
    L = op.forward(r)
    e_l = np.empty((2, op.npts))
    if root:
        x, grad = point_inputs(grid, rho, tau, False, False)
        x.lapl = np.ascontiguousarray(L)
        out = BeckeRoussel("BR").evaluate(x)
        e_l = np.ascontiguousarray(out.d_lapl)
    if comm.Get_size() > 1:
        comm.Bcast(e_l, root=0)
    extra = op.backward(e_l)
    if not root:
        return None
    shp = grid.shape
    v = np.stack([grid.assemble((out.d_rho[s] + extra[s]).reshape(shp), out.d_grad[s].reshape((3,) + shp)) for s in range(2)])
    vt = np.stack([grid.project(out.d_tau[s].reshape(shp)) for s in range(2)])
    return GridResult(grid.weight * out.e_sum, v, vt, density_stats(grid, rho, tau, grad))
