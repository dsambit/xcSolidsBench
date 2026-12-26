"""Plain capped BR exchange with the point Laplacian replaced by a smeared one, and its exact potential on the FFT grid.
The exchange hole of spin s depends on spin s alone: every quantity below is built from rho_s (user 2026-12-26).

Form 1, "avg" (lam = 0.10): the difference from a local average,

    L_s(r) = 2 [<rho_s>(r) - rho_s(r)] / w(r)^2,      w = lam n_s^(-1/3),   n_s = 2 rho_s + N_FLOOR
    <f>(r) = int K f / int K,   K(r, r') = n_s(r')^(5/6) exp[-|r - r'|^2 (a(r) + a(r')) / (4 lam^2)],   a = n_s^(2/3)

Form 2, "gauss" (c = 1.5): the Laplacian acts on the Gaussian, whose width follows the Fermi wavelength, with a mild
contribution of the decay length of the density (nu = 0.1; a strong one roughens the potential),

    L_s(r) = int [lap g_A](r - r') rho_s(r') d3r',   g_A(d) = (A/pi)^(3/2) exp(-A d^2),   A = (c/2) [a(r) + a(r')],
    a = h[(6 pi^2 n_s)^(2/3) + nu |grad rho_s|^2 / n_s^2],   n_s = rho_s + Q_FLOOR,   h(x) = x_c [1 - exp(-sum_{m=1..3} (x/x_c)^m / m)],  x_c = 1e5.

The floors are numerical (vacuum noise), and so is x_c: it lies above kappa^2 at the nucleus of every atom up to Z = 110, so that the
exchange energy scales as gamma under uniform scaling. Evaluation: the Gaussian's dependence on a(r) and a(r') is interpolated on a ladder a_i = exp(i H)
with C1 cubic convolution weights p_i (four neighbours), so every term is a convolution with one Gaussian, done in reciprocal space (exact
also where the Gaussian is narrower than the grid spacing). The potential is the derivative of this discrete energy (reverse mode by hand).
Collective over comm: ladder rungs are shared among the ranks for the FFTs, reciprocal-space slices for the rung-by-rung products.
"""
import numpy as np
from scipy import fft as sfft

from xcsb.functional.becke_roussel import BeckeRoussel
from xcsb.host.evaluate import GridResult, density_stats, point_inputs

H, N_FLOOR, BETA = 0.30, 1e-8, 5.0 / 6.0
Q_FLOOR, X_C, NU = 1e-7, 1e5, 0.1
FORMS = {"BR-avg": ("avg", 0.10), "BR-gauss": ("gauss", 1.5), "BR-avg-H": ("avg", 0.10), "BR-gauss-H": ("gauss", 1.5)}       # par: lam; c
ETA = {"BR-avg-H": -0.02319, "BR-gauss-H": 0.04954}      # modulation of the solved x (becke_roussel.py): self-consistent E(H) = -1/2 Ha (hydrogen.py)


def base(name):
    """The BR formula behind a smeared form."""
    return BeckeRoussel("BR", ETA.get(name, 0.0))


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

    def _ladder(self, a):
        """Rungs, weights p_i and dp_i/da at the inverse squared widths a."""
        t = np.log(a) / H
        self.i0 = np.floor(t).astype(int)
        self.W, dW = _weights(t - self.i0)
        self.dW = dW / (H * a)
        self.rungs = [int(i) for i in np.unique(self.i0[None] + np.arange(-1, 3)[:, None])]

    def _p(self, i):
        """p_i and its derivative on the points where the rung is active (index, value, derivative)."""
        k = i - self.i0 + 1                                       # position among the four neighbours, 0..3
        idx = np.nonzero((k >= 0) & (k <= 3))[0]
        return idx, self.W[k[idx], idx], self.dW[k[idx], idx]

    def _set(self, rho, g2):
        """Ladder position, weights and n^(5/6) of one spin channel (g2 = |grad rho|^2 is used by form 2 only)."""
        self.n = 2.0 * rho + N_FLOOR
        self.a = self.n ** (2.0 / 3.0)
        self._ladder(self.a)
        self.dW *= 2.0 * self.a / (3.0 * self.n)                   # d/dn
        self.nb = self.n ** BETA

    def _forward(self, rho, g2):
        self._set(rho, g2)
        c = np.stack([np.ones(self.npts), rho])

        def make(j):
            idx, p, _ = self._p(j)
            S = np.zeros((2, self.npts))
            S[:, idx] = p * self.nb[idx] * c[:, idx]
            return S
        A, B = np.zeros((2, self.npts)), np.zeros((2, self.npts))  # sum p_i T_i and sum p_i' T_i
        for i, T in self._convolve(make, 2, self.rungs):
            idx, p, dp = self._p(i)
            A[:, idx] += p * T[:, idx]
            B[:, idx] += dp * T[:, idx]
        A, B = _sum(self.comm, A), _sum(self.comm, B)
        return 2.0 * (A[1] / A[0] - rho) * self.a / self.lam ** 2, (A, B)

    def _backward(self, rho, g2, state, e_l):
        self._set(rho, g2)
        A, B = state
        c2, avg = 2.0 / self.lam ** 2, A[1] / A[0]
        gN = e_l * c2 * self.a / A[0]
        g = np.stack([-gN * avg, gN])
        dn = e_l * c2 * (avg - rho) * 2.0 * self.a / (3.0 * self.n) + np.sum(g * B, 0)

        def make(j):
            idx, p, _ = self._p(j)
            S = np.zeros((2, self.npts))
            S[:, idx] = p * g[:, idx]
            return S
        out = np.zeros((2, self.npts))                             # through n = 2 rho_s, and the averaged density itself
        for j, U in self._convolve(make, 2, self.rungs):
            idx, p, dp = self._p(j)
            u = U[:, idx]
            out[0, idx] += (dp * self.nb[idx] + p * BETA * self.nb[idx] / self.n[idx]) * (u[0] + rho[idx] * u[1])
            out[1, idx] += p * self.nb[idx] * u[1]
        out = _sum(self.comm, out)
        return out[1] + 2.0 * (out[0] + dn) - e_l * c2 * self.a, np.zeros(self.npts)

    def forward(self, rho, g2):
        """L (2, N) on every rank from rho and |grad rho|^2 (2, N); each spin channel from its own density."""
        self.rho, self.g2 = rho, g2
        self.same = bool(np.array_equal(rho[0], rho[1]) and np.array_equal(g2[0], g2[1]))
        q = [self._forward(rho[0], g2[0])]
        q.append(q[0] if self.same else self._forward(rho[1], g2[1]))
        self.state = [x[1] for x in q]
        return np.stack([x[0] for x in q])

    def backward(self, e_l):
        """d E / d rho_s and d E / d |grad rho_s|^2, each (2, N), through L, per grid weight, from e_l = d e / d L_s (2, N)."""
        same = self.same and np.array_equal(e_l[0], e_l[1])
        out = [self._backward(self.rho[0], self.g2[0], self.state[0], e_l[0])]
        out.append(out[0] if same else self._backward(self.rho[1], self.g2[1], self.state[1], e_l[1]))
        return tuple(np.stack(x) for x in zip(*out))


class GaussLaplacian(SmearedLaplacian):                         # form "gauss"; lam holds c
    def _kernel(self, k2, a, b):
        return -k2 * np.exp(-k2 / (2 * self.lam * (a + b)))

    @staticmethod
    def width(rho, g2, floor=Q_FLOOR):
        """a, da/drho, da/d|grad rho|^2."""
        n = np.maximum(rho, 0.0) + floor
        kf2 = (6 * np.pi ** 2 * n) ** (2.0 / 3.0)
        y = (kf2 + NU * g2 / n ** 2) / X_C
        ex = np.expm1(-(y + y ** 2 / 2 + y ** 3 / 3))
        d = (1 + ex) * (1 + y + y ** 2)
        return -X_C * ex, d * (2.0 * kf2 / (3.0 * n) - 2.0 * NU * g2 / n ** 3), d * NU / n ** 2

    def _set(self, rho, g2):
        self.a, self.da_n, self.da_g = self.width(rho, g2)
        self._ladder(self.a)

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

    def _forward(self, rho, g2):
        self._set(rho, g2)
        L, B = self._apply(rho)
        return L, B

    def _backward(self, rho, g2, B, e_l):
        self._set(rho, g2)
        U = self._apply(e_l)                                     # the operator is symmetric
        d = e_l * B + rho * U[1]                                 # d E / d a
        return U[0] + d * self.da_n, d * self.da_g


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
    r, g2 = np.empty((2, op.npts)), np.empty((2, op.npts))
    if root:
        x, grad = point_inputs(grid, rho, tau, False, False)
        r = np.ascontiguousarray(rho.reshape(2, -1))
        g2 = np.ascontiguousarray((x.grad ** 2).sum(1))
    if comm.Get_size() > 1:
        comm.Bcast(r, root=0)
        comm.Bcast(g2, root=0)
    L = op.forward(r, g2)
    e_l = np.empty((2, op.npts))
    if root:
        x.lapl = np.ascontiguousarray(L)
        out = base(name).evaluate(x)
        e_l = np.ascontiguousarray(out.d_lapl)
    if comm.Get_size() > 1:
        comm.Bcast(e_l, root=0)
    extra, extra_g = op.backward(e_l)
    if not root:
        return None
    shp = grid.shape
    v = np.stack([grid.assemble((out.d_rho[s] + extra[s]).reshape(shp), (out.d_grad[s] + 2 * extra_g[s] * x.grad[s]).reshape((3,) + shp)) for s in range(2)])
    vt = np.stack([grid.project(out.d_tau[s].reshape(shp)) for s in range(2)])
    return GridResult(grid.weight * out.e_sum, v, vt, density_stats(grid, rho, tau, grad))
