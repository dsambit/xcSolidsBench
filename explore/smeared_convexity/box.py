"""Closed-shell electrons in a periodic box: lowest eigenvalues of the orbital Hessian with the smeared or the point Laplacian, for growing
plane-wave bases, and the certified lower bound of the sufficient condition.
    python box.py basis M2 KIND           lowest triplet eigenvalue, plane waves |m|^2 <= M2, KIND none|point|gauss|avgfixed
    python box.py bound G B KIND S|T      exact eigenvalue and certified bound for LDA exchange times 1 + G q^2/(1+q^2) + B q/(1+q^2)
Prints one JSON line. The energy is a function of the spin densities on the FFT grid; its derivatives come from automatic differentiation."""
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize
from scipy.sparse.linalg import LinearOperator, eigsh

from planar import XC, a_of

jax.config.update("jax_enable_x64", True)
CXS = 0.75 * (6 / np.pi) ** (1 / 3)
J = 56                                                                        # Chebyshev nodes in ln a
STEPS = (2e-4, 1e-4)
BOX = (5.0, 3.0)                                                               # edge and well depth of the bound test
LO, HI = np.log(5e-5), np.log(0.75 * XC + 1)


class Box:
    def __init__(self, L, n, m2, wells, nocc):
        self.L, self.n, self.nocc = L, n, nocc
        f = np.fft.fftfreq(n, 1 / n)
        m = np.stack(np.meshgrid(f, f, f, indexing="ij"), -1).reshape(-1, 3)
        self.G = 2 * np.pi / L * m
        self.k2 = jnp.asarray((self.G ** 2).sum(1)).reshape(n, n, n)
        x = np.arange(n) * L / n
        self.r = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
        self.dv = L ** 3 / n ** 3
        sel = m[(m ** 2).sum(1) <= m2]
        half = [v for v in sel if tuple(v) > (0, 0, 0)]
        cols, k2, self.kv, self.kind = [np.ones(len(self.r)) / L ** 1.5], [0.0], [np.zeros(3)], [0]
        for v in half:
            ph = 2 * np.pi / L * self.r @ v
            for g, t in ((np.cos, 1), (np.sin, 2)):
                cols.append(np.sqrt(2 / L ** 3) * g(ph)); k2.append((2 * np.pi / L) ** 2 * (v @ v)); self.kv.append(2 * np.pi / L * v); self.kind.append(t)
        self.B, self.T = np.stack(cols, 1), 0.5 * np.array(k2)
        d = lambda c: (self.r - c + L / 2) % L - L / 2
        self.vext = sum(-A * np.exp(-(d(np.array(c)) ** 2).sum(1)) for A, c in wells)
        x = np.arange(J); self.xj = -np.cos(np.pi * x / (J - 1)); self.aj = np.exp(LO + (self.xj + 1) / 2 * (HI - LO))
        self.bw = (-1.0) ** x; self.bw[[0, -1]] *= 0.5
        self.E = jnp.exp(-self.k2[None, None] / (4 * jnp.asarray(self.aj[:, None] + self.aj[None])[..., None, None, None]))

    def grad(self, f):
        F = jnp.fft.fftn(f.reshape((self.n,) * 3))
        g = jnp.asarray(self.G.reshape((self.n,) * 3 + (3,)))
        return jnp.stack([jnp.fft.ifftn(1j * g[..., c] * F).real.reshape(-1) for c in range(3)])

    def weights(self, a):
        """Lagrange polynomials through the Chebyshev points in ln a (barycentric form)."""
        x = 2 * (jnp.log(a) - LO) / (HI - LO) - 1
        k = jnp.arange(J)
        Tk = lambda y: jnp.cos(k * jnp.arccos(jnp.clip(y, -1, 1))[..., None])
        c = np.ones(J); c[[0, -1]] = 2
        P = 2 / (J - 1) * Tk(x) @ jnp.diag(1 / c) @ jnp.cos(k[:, None] * jnp.arccos(self.xj)[None]) @ jnp.diag(1 / c)
        return P.T

    def lap(self, rho, w, kind):
        if kind == "point":
            return jnp.fft.ifftn(-self.k2 * jnp.fft.fftn(rho.reshape((self.n,) * 3))).real.reshape(-1)
        p = self.weights(a_of(rho, jnp.sqrt((w ** 2).sum(0) + 1e-24)))
        s = jnp.fft.fftn((p * rho).reshape((J,) + (self.n,) * 3), axes=(1, 2, 3))
        t = jnp.einsum("ijxyz,jxyz->ixyz", self.E, s) * -self.k2
        return (p * jnp.fft.ifftn(t, axes=(1, 2, 3)).real.reshape(J, -1)).sum(0)

    def hartree(self, n):
        F = jnp.fft.fftn(n.reshape((self.n,) * 3)) / self.n ** 3
        k2 = jnp.where(self.k2 == 0, 1, self.k2)
        return 0.5 * self.L ** 3 * jnp.sum(jnp.where(self.k2 == 0, 0, 4 * jnp.pi / k2) * (F.real ** 2 + F.imag ** 2))

    def scf(self, exc, tol=1e-11):
        """Closed shell: v = d(E_H + E_xc)/d rho_s on the grid; Anderson mixing of the density."""
        ehxc = jax.jit(jax.grad(lambda r: self.hartree(2 * r) + exc(r, r)))
        v = np.zeros(len(self.r)); X, F = [], []
        rho = None
        for it in range(200):
            h = np.diag(self.T) + self.B.T @ ((self.vext + v)[:, None] * self.B) * self.dv
            e, c = np.linalg.eigh(h)
            new = ((self.B @ c[:, : self.nocc]) ** 2).sum(1)
            if rho is not None and np.abs(new - rho).max() < tol:
                break
            if rho is None:
                rho = new
            else:
                X.append(rho); F.append(new - rho); X, F = X[-8:], F[-8:]
                A = np.stack(F); g = A @ A.T; g += 1e-14 * np.trace(g) * np.eye(len(g))
                q = np.linalg.solve(g, np.ones(len(g))); q /= q.sum()
                rho = np.maximum(q @ (np.stack(X) + 0.5 * A), 1e-9)
            v = np.asarray(ehxc(jnp.asarray(rho))) / (2 * self.dv)
        else:
            raise RuntimeError("SCF not converged")
        self.e, self.c, self.rho, self.h = e, c, rho, h
        return rho


def exchange(box, g, b, kind):
    def exc(ru, rd):
        t = 0
        for r in (ru, rd):
            w = box.grad(r)
            q = box.lap(r, w, kind) / (4 * (6 * jnp.pi ** 2 * r) ** (2 / 3) * r) if kind != "none" else 0 * r
            t = t + jnp.sum(r ** (4 / 3) * (1 + (g * q ** 2 + b * q) / (1 + q ** 2)))
        return -CXS * t * box.dv
    return exc


def basis(m2, kind):
    """LDA exchange plus 1/2 c_T (L_up - L_dn)^2 / (n + 0.05)^2: the closed-shell state does not depend on the kind of Laplacian."""
    box = Box(6.0, 2 * int(2 * np.sqrt(m2)) // 2 * 1 + 3, m2, [(6.0, (1.8, 3.0, 3.0)), (6.0, (4.2, 3.0, 3.0))], 2)
    lda = exchange(box, 0.0, 0.0, "none")
    rho = jnp.asarray(box.scf(lda))
    cT = -0.003

    def trip(f):                                                              # rho_s = rho +- f / 2
        ru, rd = rho + f / 2, rho - f / 2
        t = lda(ru, rd)
        if kind != "none":
            d = box.lap(ru, box.grad(ru), kind) - box.lap(rd, box.grad(rd), kind)
            t = t + 0.5 * cT * jnp.sum(d ** 2 / (2 * rho + 0.05) ** 2) * box.dv
        return t
    hv = jax.jit(lambda f: jax.jvp(jax.grad(trip), (jnp.zeros_like(rho),), (f,))[1])
    phi = box.B @ box.c
    no, nv = box.nocc, len(box.e) - box.nocc
    O, V = np.sqrt(2) * phi[:, :no], phi[:, no:]
    de = (box.e[no:, None] - box.e[None, :no]).ravel()

    def mv(x):
        u = V @ x.reshape(nv, no)
        f = 2 * (O * u).sum(1)
        return de * x.ravel() + (V.T @ (np.asarray(hv(jnp.asarray(f)))[:, None] * O)).ravel()   # 1/2 d2Q: K f times f / 2
    N = no * nv
    if N < 500:                                                                # small: the full matrix
        val = np.linalg.eigvalsh(np.stack([mv(x) for x in np.eye(N)]))[0]
    else:
        val = eigsh(LinearOperator((N, N), matvec=mv, dtype=float), k=1, which="SA", tol=1e-5, ncv=60, v0=np.random.default_rng(3).normal(size=N))[0][0]
    return {"task": "basis", "m2": m2, "kind": kind, "k_max": 2 * np.pi / 6 * np.sqrt(m2), "waves": len(box.e), "gap": box.e[no] - box.e[no - 1], "eig": float(val),
            "rho": [float(rho.min()), float(rho.max())]}


def bound(g, b, kind, ch):
    L = BOX[0]; q = L / 2
    wells = [(BOX[1] * (1 + 0.03 * i), np.array(c)) for i, c in enumerate(((L / 2 - q / 2,) * 3, (L / 2 + q / 2, L / 2 + q / 2, L / 2 - q / 2), (L / 2 + q / 2, L / 2 - q / 2, L / 2 + q / 2), (L / 2 - q / 2, L / 2 + q / 2, L / 2 + q / 2)))]
    box = Box(L, 13, 9, wells, 4)
    exc = exchange(box, g, b, kind)
    rho = jnp.asarray(box.scf(exc)); sg = 1 if ch == "S" else -1
    no, nv = 4, len(box.e) - 4
    phi = box.B @ box.c
    O, V = np.sqrt(2) * phi[:, :no], phi[:, no:]
    gr = lambda A: np.asarray(jax.vmap(box.grad, in_axes=1, out_axes=2)(jnp.asarray(A)))   # (3, pts, col)
    dO, dV = gr(O), gr(V)
    de = (box.e[no:, None] - box.e[None, :no]).ravel()
    f = 2 * (V[:, :, None] * O[:, None, :]).reshape(len(V), -1)               # change of the total (S) or spin (T) density for each (a, i)
    df = 2 * (dV[:, :, :, None] * O[None, :, None, :] + V[None, :, :, None] * dO[:, :, None, :]).reshape(3, len(V), -1)
    E = lambda x: exc(rho + x / 2, rho + sg * x / 2) + (box.hartree(x) if ch == "S" else 0.0)
    hv = jax.jit(jax.vmap(lambda y: jax.jvp(jax.grad(E), (jnp.zeros_like(rho),), (y,))[1]))
    Kf = np.concatenate([np.asarray(hv(jnp.asarray(f[:, i:i + 60].T))) for i in range(0, f.shape[1], 60)]).T
    full = f.T @ Kf; full = 0.5 * (full + full.T)                             # second derivative of E_xc (and E_H, singlet) on the products
    M = np.diag(de) + 0.5 * full
    exact = np.linalg.eigvalsh(M)[0]
    # check: total energy of the rotated orbitals along the lowest mode
    U = np.linalg.eigh(M)[1][:, 0].reshape(nv, no)
    pairs = (1, 1) if ch == "S" else (1, -1)

    def etot(t):
        rs, ek = [], 0.0
        for sgn in pairs:
            c = box.c[:, :no] + sgn * t / np.sqrt(2) * box.c[:, no:] @ U
            ev, z = np.linalg.eigh(c.T @ c); c = c @ (z / np.sqrt(ev)) @ z.T
            p = box.B @ c; rs.append(jnp.asarray((p ** 2).sum(1))); ek += (box.T[:, None] * c ** 2).sum()
        return ek + float(((rs[0] + rs[1]) * box.vext).sum() * box.dv + box.hartree(rs[0] + rs[1]) + exc(*rs))
    d = [(etot(t) + etot(-t) - 2 * etot(0.0)) / (2 * t * t) for t in STEPS]
    fd = (4 * d[1] - d[0]) / 3
    # local second derivatives at fixed L: only rho_s (no explicit gradient in this integrand); in the channel variables H/2 per spin
    w = box.grad(rho); Lap = box.lap(rho, w, kind) if kind != "none" else 0 * rho

    def loc(r, l):
        t = l / (4 * (6 * jnp.pi ** 2 * r) ** (2 / 3) * r)
        return -CXS * r ** (4 / 3) * (1 + (g * t ** 2 + b * t) / (1 + t ** 2))
    Hrr = 0.5 * np.asarray(jax.vmap(jax.grad(jax.grad(loc)))(rho, Lap))
    W = full - (f * (Hrr * box.dv)[:, None]).T @ f
    n = 2 * np.asarray(rho); dn = 2 * np.asarray(w)
    kn = np.log(np.array([1e-3, 0.02, 0.1, 0.4]))
    eH = box.e[no - 1]
    hvv = np.diag(box.e[no:])

    def cert(p):
        y = np.exp(np.interp(np.log(n), kn, p[:4])); x = np.exp(np.interp(np.log(n), kn, p[4:8]))
        om, chi = y / n, x / (4 * n)
        G = (f * (om * box.dv)[:, None]).T @ f + sum((d * (chi * box.dv)[:, None]).T @ d for d in df)
        s = max(-LG(W, G), 0.0)
        om, chi = s * om, s * chi
        mu = 4 * n * chi * (1 + np.exp(p[8]))
        if mu.max() >= 0.98:
            return 1.0 + mu.max(), None
        # pointwise matrix in (a_i, b_i): Schur complement on the gradients
        S11, S22 = Hrr - om, -chi
        # f = 2 O.a, grad f = 2 (O b + dO a)
        A = 2 * np.einsum("p,pi,pj->pij", S11, O, O) + 2 * np.einsum("p,cpi,cpj->pij", S22, dO, dO)
        A[:, range(no), range(no)] += eH - box.e[:no]
        # b block: mu/2 + 2 S22 O O^T (same for each direction); coupling 2 S22 O dO
        den = mu / 2 + 2 * S22 * n                                            # along O (|O|^2 = n)
        A -= np.einsum("p,cpi,cpj->pij", np.divide((2 * S22) ** 2 * n, den, out=np.zeros_like(den), where=den > 0), dO, dO)
        beta = np.maximum(-np.linalg.eigvalsh(A)[:, 0], 0)
        H = hvv - eH * np.eye(nv) - (V * (beta * box.dv)[:, None]).T @ V - 0.5 * sum((d * (mu * box.dv)[:, None]).T @ d for d in dV)
        return -np.linalg.eigvalsh(H)[0], (s, float(mu.max()), float(beta.max()))

    def LG(W, G):
        c = np.linalg.cholesky(G + 1e-12 * np.trace(G) / len(G) * np.eye(len(G)))
        z = np.linalg.solve(c, W); z = np.linalg.solve(c, z.T)
        return np.linalg.eigvalsh(0.5 * (z + z.T))[0]
    best = None
    for x0 in (-6.0, -3.0, -1.0):
        o = optimize.minimize(lambda p: cert(p)[0], np.r_[np.zeros(4), np.full(4, x0), 0.0], method="Nelder-Mead", options={"maxfev": 260, "xatol": 0.05, "fatol": 1e-4})
        if best is None or o.fun < best.fun:
            best = o
    return {"task": "bound", "g": g, "b": b, "kind": kind, "ch": ch, "gap": float(box.e[no] - eH), "exact": float(exact), "energy_differences": float(fd), "bound": float(-best.fun), "fields": cert(best.x)[1],
            "n": [float(n.min()), float(n.max())], "waves": len(box.e)}


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) > 5:
        BOX = (float(a[5]), float(a[6]))
    r = basis(int(a[1]), a[2]) if a[0] == "basis" else bound(float(a[1]), float(a[2]), a[3], a[4])
    print(json.dumps(r))
