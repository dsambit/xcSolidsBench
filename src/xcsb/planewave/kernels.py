"""The model's smeared quantities in plane waves (formulation of xcHoleModelMeta, sections on the filtered first and second derivatives).

A Gaussian of exponent b multiplies the plane wave exp(iqr) by exp(-q^2/(4b)). With widths that vary in space every kernel is separated,

    orbitals   exp(-q^2/(4 b(r)))               = sum_m u_m(a(r)) v_m(q),            b = 2 a
    density    exp(-q^2/(4 [a(r) + a(r')]))     = sum_mn u_m(a(r)) K_mn(q) u_n(a(r'))

and each term costs one Fourier transform. The u_m are combinations of quintic B-splines in ln(a + A0) (C4), chosen by a singular value
decomposition of the interpolated kernel; TOL bounds what is left out. Energies built on them have exact discrete derivatives: u' is the
derivative of the same splines."""
from __future__ import annotations

import copy

import numpy as np
from xchole.core.gaussian_filter import C_WIDTH, GROW, STEP, WIDTH_TOL, _spline, bspline, width_grad

from .device import host

A0 = 0.01                # numerical: offset of the width lattice (bohr^-2); narrower widths (densities below 3e-5) are resolved less and carry nothing
TOL = 1e-6               # numerical: singular values left out (relative)
A_FINE = 100.0           # the lattice grows by GROW above it; the widths of densities up to about 25 bohr^-3 per spin lie below


class Widths:
    """The B-splines of the width a in [0, c X/2]."""

    def __init__(self):
        t, d, end = [np.log(A0)], STEP, np.log(0.5 * C_WIDTH * WIDTH_TOL + A0)
        while t[-1] < end:
            d *= GROW if t[-1] > np.log(A_FINE) else 1.0
            t.append(t[-1] + d)
        self.nodes, self.nb = np.maximum(np.exp(t) - A0, 0.0), len(t)
        self.knots, self.coef = _spline(np.array(t))

    def compress(self, table):
        """(P (rank, basis), the factors' node coefficients (rank, node)) of a kernel given at the nodes and a sample of its other arguments."""
        U, s, _ = np.linalg.svd(self.coef @ table, full_matrices=False)
        P = U[:, s > TOL * s[0]].T
        return P, P @ self.coef

    def factors(self, P, a, xp):
        """(u, du/da) (rank, n)."""
        k, (B, B1) = bspline(self.knots, self.nb, xp.log(a + A0), 1, xp)
        idx, P = k[None] + xp.arange(6)[:, None], xp.asarray(P)
        u, d = xp.zeros((len(P), a.size)), xp.zeros((len(P), a.size))
        for j in range(6):
            c = P[:, idx[j]]
            u += c * B[j]
            d += c * B1[j]
        return u, d / (a + A0)


FIT_TOL = 1e-6             # the relative weighted error of a fitted expansion, as TOL of the general one


def _gauss(q2, a):
    """exp(-q^2/(4 a)), 0 for a = 0 (1 at q = 0)."""
    return np.exp(-q2 / (4 * np.maximum(a, 1e-300)))


class SmearedGradient:
    """G psi = int [grad g_b](r - r') psi(r') dr' for |q| up to qmax: sum_m u_m(a(r)) FFT^-1[i q v_m(q^2) c]. dtype: the precision of the smeared fields (sums over bands are double)."""
    compress = True                                       # H uses the compressed form of the gradient part (solver.System.compressed)

    def __init__(self, qmax, xp=np, dtype=np.complex64):
        self.xp, self.W, self.dtype = xp, Widths(), dtype
        q2 = np.concatenate([[0.0], np.geomspace(1e-4, qmax ** 2, 400)])
        self.P, self.D = self.W.compress(_gauss(q2[None], 2 * self.W.nodes[:, None]))
        self.rank = len(self.P)

    def fitted(self, A, B, tol=FIT_TOL, rank=None):
        """The best separable form with fewer terms for given weights of the widths and of the wave numbers: A = sum_a w_a u(a) u(a)^T and
        B = sum_q w_q v(q) v(q)^T of this kernel. The weighted singular values S of sum_m u_m v_m are those of A^(1/2) B^(1/2); the new factors are linear
        combinations of the old ones, so they stay analytic in a. `error` is the relative weighted rms error, (sum_{i > rank} S_i^2/sum S_i^2)^(1/2);
        the rank is the smallest one with error <= tol."""
        def root(M):
            e, V = np.linalg.eigh(0.5 * (M + M.T))
            e = np.maximum(e, 1e-15 * e[-1])
            return (V * np.sqrt(e)) @ V.T, (V / np.sqrt(e)) @ V.T
        (Ah, Ai), (Bh, Bi) = root(A), root(B)
        U, S, Vt = np.linalg.svd(Ah @ Bh)
        tail = np.sqrt(np.append(np.cumsum(S[::-1] ** 2)[::-1], 0.0) / (S ** 2).sum())            # tail[r]: the error with r terms
        r, new = rank or int(np.argmax(tail <= tol)), copy.copy(self)
        x = np.sqrt(S[:r])[:, None]
        new.P, new.D, new.rank, new.error = (x * (U[:, :r].T @ Ai)) @ self.P, (x * (Vt[:r] @ Bi)) @ self.D, r, float(tail[r])
        return new

    def u(self, a):
        return self.W.factors(self.P, a, self.xp)

    def v(self, q2):
        """v_m at q2 (numpy)."""
        return self.D @ _gauss(q2[None], 2 * self.W.nodes[:, None])


class PointGradient:
    """The gradient itself: the kernel 1. Point functionals run in the standard mode: the full H in every step, double precision."""
    rank, compress, dtype = 1, False, np.complex128

    def __init__(self, qmax=None, xp=np):
        self.xp = xp

    def u(self, a):
        return self.xp.ones((1, a.size)), self.xp.zeros((1, a.size))

    def v(self, q2):
        return np.ones((1, len(q2)))


class DensityFilter:
    """H_ij(r) = int [d_i d_j g_A](r - r') rho(r') dr', A = a(r) + a(r'), and with first=True the filtered gradient; the transpose."""
    PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))

    def __init__(self, cell):
        self.cell, self.W = cell, Widths()
        xp, x = cell.xp, self.W.nodes
        q2, inverse = np.unique(np.round(host(cell.q2), 9), return_inverse=True)
        A = x[:, None] + x[None]
        sample = np.concatenate([[0.0], np.geomspace(1e-3, q2.max(), 100)])
        self.P, D = self.W.compress(_gauss(sample[:, None, None], A[None]).transpose(1, 0, 2).reshape(len(x), -1))
        self.rank, D = len(D), xp.asarray(D)
        K, A = xp.empty((self.rank, self.rank, len(q2))), xp.asarray(A)
        for i in range(0, len(q2), 2048):
            g = xp.exp(-xp.asarray(q2[i:i + 2048])[:, None, None] / (4 * xp.maximum(A, 1e-300)))
            K[:, :, i:i + 2048] = xp.moveaxis(D @ g @ D.T, 0, 2)
        self.K, self.shell = K, xp.asarray(inverse.reshape(-1))
        q = cell.q
        self.second = xp.stack([-q[i] * q[j] for i, j in self.PAIRS]) * cell.inside

    def _kernel(self, S):
        """sum_n K_mn S_n, in slices of reciprocal space."""
        xp, out = self.cell.xp, self.cell.xp.empty_like(S)
        for i in range(0, S.shape[1], 65536):
            out[:, i:i + 65536] = xp.einsum("mnq,nq->mq", self.K[:, :, self.shell[i:i + 65536]], S[:, i:i + 65536])
        return out

    def _symbols(self, rows):
        return [self.second[c] for c in range(6)] + [1j * self.cell.q[c] * self.cell.inside for c in range(rows - 6)]

    def forward(self, rho, grad, first=False):
        """(H (6 or 9, n), state)."""
        xp, rows = self.cell.xp, 9 if first else 6
        a, ar, ag = width_grad(rho, grad, xp)
        u, du = self.W.factors(self.P, a, xp)
        T = self._kernel(self.cell.to_q(u * rho))
        H, dH = xp.empty((rows, a.size)), xp.empty((rows, a.size))                                   # dH: the derivative in the width at r
        for c, s in enumerate(self._symbols(rows)):
            h = self.cell.to_r(s * T)
            H[c], dH[c] = (u * h).sum(0), (du * h).sum(0)
        return H, (rho, ar, ag, u, du, dH)

    def adjoint(self, state, e):
        """(v_rho, v_grad): sum_c e_c dH_c = v_rho drho + v_grad . dgrad."""
        rho, ar, ag, u, du, dH = state
        S = 0
        for c, s in enumerate(self._symbols(len(e))):
            S = S + s.conj() * self.cell.to_q(u * e[c])
        Q = self.cell.to_r(self._kernel(S))
        va = (e * dH).sum(0) + rho * (du * Q).sum(0)
        return (u * Q).sum(0) + va * ar, va * ag

