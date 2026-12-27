"""metaVV10 (xchole.metavv10; formulas there) in a periodic cell: the double integral by Fourier transforms, every image included.

With c = kappa/omega_0 the pair function is a product of three simple poles in u^2, with an analytic transform:

    Phi = -(3/2) / [omega omega' (omega + omega') (u^2 + c) (u^2 + c') (u^2 + c'')],      c'' = (kappa + kappa')/(omega + omega')
    int Phi exp(-iq.u) du = -(3/2) 2 pi^2/[omega omega' (omega + omega')] D[c, c'', c'],   D the second divided difference of exp(-q sqrt(c))/q in c

kappa stands for the density, n = 9 pi (kappa/(1.5 pi b))^6, and t = (omega_bar(n)/omega_0)^(1/2) lies in (0, 1], 1 in a uniform gas. The kernel is separated
as sum_mn u_m(n, t) K_mn(q) u_n(n', t'), the u_m combinations of products of quintic B-splines in ln(n + N0) and ln(t + T0), chosen by a singular value
decomposition of (n n')^(1/2) Phi, whose transform is of the order of beta: what is left out is relative to the local energy beta n.
One Fourier transform per term and per power of J (1; J and J^2 for a polarized density). The energy is that of the separated kernel and the potential its exact derivative (tests/test_metavv10.py)."""
from __future__ import annotations

import numpy as np
from xchole.core.gaussian_filter import _spline, bspline
from xchole.metavv10 import local
from xchole.metavv10.local import C_VV10

from .device import from_jax, host, to_jax

N0, N_MAX = 1e-12, 50.0         # numerical: offset and end of the lattice of n (bohr^-3)
T0 = 0.1                        # numerical: offset of the lattice of t
STEP_N, STEP_T = 1.0, 0.12      # the spacings
TOL = 1e-5                      # singular values left out (relative)


def _first(si, sj, q):
    """(e^(-q si) - e^(-q sj))/(q (cj - ci)), s = sqrt(c), without cancellation."""
    x = 0.5 * q * np.abs(si - sj)
    return np.exp(-q * np.minimum(si, sj)) * np.where(x > 1e-8, -np.expm1(-2 * x) / np.maximum(2 * x, 1e-300), 1 - x) / (si + sj)


def _second(c1, c2, c3, q):
    """D[c1, c3, c2]: the second divided difference, c3 between c1 and c2."""
    c1, c2, c3 = (v.astype(float) for v in np.broadcast_arrays(c1, c2, c3))
    s1, s2, s3 = np.sqrt(c1), np.sqrt(c2), np.sqrt(c3)
    near = np.abs(c1 - c2) < 0.02 * (c1 + c2)
    out = np.array((_first(s1, s3, q) - _first(s3, s2, q)) / np.where(near, 1.0, c2 - c1))
    x, w = np.polynomial.legendre.leggauss(5)                                 # near: the integral of the second derivative over the simplex
    x, w, I, (c1, c2, c3) = 0.5 * (x + 1), 0.5 * w, 0.0, (v[near] for v in (c1, c2, c3))
    for a, wa in zip(x, w):
        for b, wb in zip(x, w):
            s = np.sqrt(c1 + a * (c3 - c1) + a * b * (c2 - c3))
            I = I + wa * wb * a * np.exp(-q * s) * (1 + q * s) / (4 * s ** 3)
    out[near] = I
    return out


def transform(c, k, c1, k1, q):
    """int Phi(u; c, kappa; c', kappa') exp(-iq.u) du."""
    o, o1 = k / c, k1 / c1
    return -3 * np.pi ** 2 / (o * o1 * (o + o1)) * _second(c, c1, (k + k1) / (o + o1), q)


class PairKernel:
    """The separated kernel for the wave numbers of a cell."""

    def __init__(self, cell, b, tol=TOL):
        self.cell, self.k0, xp = cell, 1.5 * np.pi * b, cell.xp
        nodes = lambda a, z, h: np.linspace(a, z, int(np.ceil((z - a) / h)) + 1)                                       # noqa: E731
        x, y = nodes(np.log(N0), np.log(N_MAX + N0), STEP_N), nodes(np.log(T0), np.log(1 + T0), STEP_T)
        (self.kx, Cx), (self.ky, Cy) = _spline(x), _spline(y)
        n, t = (v.reshape(-1) for v in np.meshgrid(np.exp(x), np.maximum(np.exp(y) - T0, 1e-5), indexing="ij"))
        k, self.shape, scale = self.k0 * (n / (9 * np.pi)) ** (1 / 6), (len(x), len(y)), np.sqrt(n)
        c = k * t * t / np.sqrt(4 * np.pi / 3 * n)
        q2, inverse = np.unique(np.round(host(cell.q2), 9), return_inverse=True)
        q = np.sqrt(q2)

        def table(q):                                                                # (node, node') at one q
            return transform(c[:, None], k[:, None], c[None], k[None], q) * scale[:, None] * scale[None]
        C = np.kron(Cx, Cy)
        sample = np.concatenate([[0.0], np.geomspace(1e-3, max(q.max(), 0.1), 24)])
        U, s, _ = np.linalg.svd(np.concatenate([C @ table(v) for v in sample], axis=1), full_matrices=False)
        P = U[:, s > tol * s[0]].T
        self.rank, D = len(P), xp.asarray(P @ C)
        self.P = xp.asarray(P.reshape(self.rank, *self.shape))
        knots = np.linspace(0.0, max(q.max(), 0.1) ** 0.25, 120) ** 4                 # K is smooth in q: tabulated, then interpolated to the shells
        K = np.stack([host(D @ xp.asarray(table(v)) @ D.T) for v in knots], axis=-1)
        from scipy.interpolate import CubicSpline
        self.K = xp.asarray(CubicSpline(knots ** 0.25, K, axis=-1)(q ** 0.25))
        self.index = xp.asarray(inverse.reshape(-1))

    def u(self, omega, kappa):
        """u_m (rank, n) and its derivatives in omega_0 and in kappa."""
        xp, P = self.cell.xp, self.P
        n = 9 * np.pi * (kappa / self.k0) ** 6
        t, m = xp.sqrt(xp.sqrt(4 * np.pi / 3 * n) / omega), n + N0
        ix, (A, A1) = bspline(self.kx, self.shape[0], xp.log(m), 1, xp)
        iy, (B, B1) = bspline(self.ky, self.shape[1], xp.log(t + T0), 1, xp)
        f, fx, fy = (xp.zeros((self.rank, n.size)) for _ in range(3))
        for i in range(6):
            g, gy = 0.0, 0.0
            for j in range(6):
                p = P[:, ix + i, iy + j]
                g, gy = g + p * B[j], gy + p * B1[j]
            f += g * A[i]
            fx += g * A1[i]
            fy += gy * A[i]
        s = m ** -0.5
        f *= s
        fy *= s * t / (t + T0)                                                       # d/d ln t; ln t = (ln n)/4 - (ln omega_0)/2 + const, n ~ kappa^6
        return f, -0.5 * fy / omega, (6 * n / m * (s * fx - 0.5 * f) + 1.5 * fy) / kappa

    def convolve(self, f):
        """int sum_n K_mn(r - r') f_n(r') dr'."""
        xp, S = self.cell.xp, self.cell.to_q(f)
        out = xp.empty_like(S)
        for i in range(0, S.shape[1], 65536):
            out[:, i:i + 65536] = xp.einsum("mnq,nq->mq", self.K[:, :, self.index[i:i + 65536]], S[:, i:i + 65536])
        return self.cell.to_r(out)

    def integrals(self, n, omega, kappa, J=None):
        """V = (A, V_omega, V_kappa, V_J) (4, n), as xchole.metavv10.pairs."""
        u, uo, uk = self.u(omega, kappa)
        T, VJ = self.convolve(u * n), 0 * n
        if J is not None:
            S1, S2 = self.convolve(u * (n * J)), self.convolve(u * (n * J * J))
            T = T - 0.5 * J * S1 - 0.5 * J * J * S2
            VJ = -(u * (0.5 * S1 + J * S2)).sum(0)
        return self.cell.xp.stack([(u * T).sum(0), (uo * T).sum(0), (uk * T).sum(0), VJ])


class WithMetaVV10:
    """A functional of functionals.py plus metaVV10; J from the functional's own gradient and tau (its `ingredients`)."""

    def __init__(self, base, b, C=C_VV10):
        self.base, self.cell, self.kernel, self.width = base, base.cell, base.kernel, base.width
        self.p, self.pairs = (float(b), float(C)), PairKernel(base.cell, b)

    def nonlocal_part(self, spins):
        """(E, [(v_rho, v_p, v_t)] per spin)."""
        cell, xp, a, b = self.cell, self.cell.xp, spins[0], spins[-1]
        grad = cell.grad(a["rho"] + b["rho"])
        s = (grad * grad).sum(0)
        if len(spins) == 2:
            (ga, ta, back_a), (gb, tb, back_b) = (self.base.ingredients(x) for x in spins)
            g, t = ga + gb, ta + tb
            sw = (g * g).sum(0)
        else:
            sw, t = s, s
        w = to_jax(xp, xp.full(cell.n, cell.w))
        d = [to_jax(xp, x) for x in (a["rho"], b["rho"], s, sw, t)]
        n, omega, kappa, J, _ = (from_jax(xp, x) for x in local.evaluate(self.p, w, d))
        V = self.pairs.integrals(n, omega, kappa, J if len(spins) == 2 else None)
        E, _, v = local.potential(self.p, w, d, to_jax(xp, V))
        vu, vd, vs, vw, vt = (from_jax(xp, x) / cell.w for x in v)
        v_s = -2 * cell.div(vs * grad)
        if len(spins) == 1:
            return float(E.sum()), [(vu + v_s, 0 * a["p"], 0 * a["t"])]
        out = []
        for v1, back in ((vu, back_a), (vd, back_b)):
            r, p, k = back(2 * vw * g, vt)
            out.append((v1 + v_s + r, p, k))
        return float(E.sum()), out

    def __call__(self, spins):
        e, vs = self.base(spins)
        e1, v1 = self.nonlocal_part(spins)
        return e + e1, [tuple(x + y for x, y in zip(*v)) for v in zip(vs, v1)]
