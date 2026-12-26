"""Self-consistent hydrogen atom with capped BR exchange (one electron, exchange + Hartree) and any of the three Laplacians. The solved
shape parameter of the hole is multiplied by 1 + eta m, m = 2 tau_W^2 / (tau_W^2 + tau^2) (= 1 here), before the cap.  The same eta on fixed
Hartree-Fock densities of spherical atoms: exchange energy and roughness of the exchange potential.
    python hydrogen.py OUT.json        solves E_SCF(eta) = -1/2 Ha for both smeared Laplacians
The orbital is expanded in Laguerre functions e^(-r) L_n^(2)(2 r); the energy is minimized with its exact gradient (JAX)."""
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize
from scipy.special import eval_genlaguerre, gammaln

from smeared import FORMS, N_FLOOR, NU, Q_FLOOR, X_C
from xcsb.functional.becke_roussel import C_E, C_U, SHARPNESS, TAU_FLOOR, X_CAP, solve_x

jax.config.update("jax_enable_x64", True)


@jax.custom_jvp
def root(u):
    return jax.pure_callback(solve_x, jax.ShapeDtypeStruct(u.shape, u.dtype), u)


@root.defjvp
def _root(p, t):
    z = root(p[0])
    return z, 3 * z * z * jnp.exp(-2 * z / 3) / (2 * (z * z - 2 * z + 3)) * t[0]


def shape(d, g2, tau, L, eta=0.0):
    """Modulated and capped shape parameter x of the hole."""
    z = root((L - 4 * (tau - g2 / (8 * d))) / (6 * C_U * d ** (5 / 3)))
    tw2 = (g2 / (8 * d)) ** 2
    z = z * (1 + 2 * eta * tw2 / (tw2 + tau ** 2 + TAU_FLOOR ** 2))
    return X_CAP - jnp.logaddexp(0.0, SHARPNESS * (X_CAP - z)) / SHARPNESS


def e_x(d, g2, tau, L, eta=0.0):
    """Energy density of one spin channel."""
    x = shape(d, g2, tau, L, eta)
    p, m = jnp.exp(x / 3), jnp.exp(-2 * x / 3)
    return C_E * d ** (4 / 3) * ((p - m) / x - 0.5 * m)


def width(form, d, g2):
    if form == "avg":
        return (2 * d + N_FLOOR) ** (2 / 3)
    d = d + Q_FLOOR
    y = ((6 * jnp.pi ** 2 * d) ** (2 / 3) + NU * g2 / d ** 2) / X_C
    return -X_C * jnp.expm1(-(y + y ** 2 / 2 + y ** 3 / 3))


def smeared(form, r, w, d, g2):
    par = FORMS["BR-" + form][1]
    R, P, a = r[:, None], r[None], width(form, d, g2)
    A = (a[:, None] + a[None]) * (0.25 / par ** 2 if form == "avg" else 0.5 * par)
    m, p = jnp.exp(-A * (R - P) ** 2), jnp.exp(-A * (R + P) ** 2)
    J = jnp.pi * w[None] * P / (A * R)
    if form == "avg":
        K = (2 * d[None] + N_FLOOR) ** (5 / 6) * J * (m - p)
        return 2 * ((K @ d) / K.sum(1) - d) * a / par ** 2
    lap = 4 * A * (A * (R - P) ** 2 * m - A * (R + P) ** 2 * p + m - p) - 6 * A * (m - p)
    return ((A / jnp.pi) ** 1.5 * J * lap) @ d


class Atom:
    def __init__(self, nb=14, n=500, a=1e-4, b=22.0, Z=1.0):
        x, wx = np.polynomial.legendre.leggauss(n)
        lo, hi = np.log(a), np.log(b)
        r = np.exp(lo + 0.5 * (x + 1) * (hi - lo)); w = 0.5 * (hi - lo) * wx * r            # in units of 1/Z
        P = legvander(x, n)                                          # cumulative integral of the interpolating polynomial, node to node
        D = np.concatenate([x[:, None] + 1, P[:, 2:] - P[:, :-2]], 1)  # (2 k + 1) int_-1^x P_k
        self.cum = jnp.asarray((D @ P[:, :n].T) * 0.5 * (hi - lo) * 0.5 * wx * r)
        N = [np.exp(0.5 * (np.log(8.0) + gammaln(k + 1) - gammaln(k + 3))) / np.sqrt(4 * np.pi) for k in range(nb)]
        f = np.array([N[k] * np.exp(-r) * eval_genlaguerre(k, 2, 2 * r) for k in range(nb)])
        d1 = np.array([N[k] * np.exp(-r) * (-eval_genlaguerre(k, 2, 2 * r) - 2 * (eval_genlaguerre(k - 1, 3, 2 * r) if k else 0)) for k in range(nb)])
        d2 = np.array([N[k] * np.exp(-r) * (eval_genlaguerre(k, 2, 2 * r) + 4 * (eval_genlaguerre(k - 1, 3, 2 * r) if k else 0)
                                            + 4 * (eval_genlaguerre(k - 2, 4, 2 * r) if k > 1 else 0)) for k in range(nb)])
        self.r, self.w, self.f, self.d1, self.d2, self.nb = map(jnp.asarray, (r, w, f, d1, d2, nb))
        self.nb, self.Z = nb, Z
        self.r, self.w, self.cum = self.r / Z, self.w / Z, self.cum / Z
        self.f, self.d1, self.d2 = self.f * Z ** 1.5, self.d1 * Z ** 2.5, self.d2 * Z ** 3.5
        self.vg = {k: jax.jit(jax.value_and_grad(lambda c, eta, k=k: self.energy(c, eta, k)[0])) for k in ("point", "avg", "gauss")}
        self.parts = {k: jax.jit(lambda c, eta, k=k: self.energy(c, eta, k)[1]) for k in ("point", "avg", "gauss")}

    def fields(self, c):
        c = c / jnp.sqrt(jnp.sum(c ** 2))
        p, q, s = c @ self.f, c @ self.d1, c @ self.d2
        return p * p, 2 * p * q, q * q / 2, 2 * q * q + 2 * p * s + 4 * p * q / self.r        # rho, rho', tau, laplacian

    def energy(self, c, eta, form):
        r, w = self.r, 4 * jnp.pi * self.r ** 2 * self.w
        d, g, tau, lap = self.fields(c)
        g2 = g * g
        L = lap if form == "point" else smeared(form, r, self.w, d, g2)
        q = self.cum @ (4 * jnp.pi * r ** 2 * d)                       # Hartree energy = int q(r) rho / r with the enclosed charge q
        e = e_x(d, g2, tau, L, eta)
        T, V, EH, EX = jnp.sum(w * tau), -self.Z * jnp.sum(w * d / r), jnp.sum(w * d * q / r), jnp.sum(w * e)
        return T + V + EH + EX, (T, V, EH, EX)

    def scf(self, form, eta, c0=None):
        """Minimum of the energy (Ha), coefficients, largest gradient."""
        c0 = np.eye(self.nb)[0] if c0 is None else c0
        o = minimize(lambda c: tuple(np.asarray(v, float) for v in self.vg[form](c, eta)), c0, jac=True, method="BFGS", options=dict(gtol=1e-8, maxiter=400))
        return float(o.fun), o.x / np.linalg.norm(o.x), float(np.abs(o.jac).max())


def potential(form, eta, r, w, d, g, tau, lap):
    """Exchange energy and multiplicative potential of one spin channel (radial)."""
    W = 4 * jnp.pi * r ** 2 * w

    def E(d, g):
        L = lap if form == "point" else smeared(form, r, w, d, g * g)
        return jnp.sum(W * e_x(d, g * g, tau, L, eta))
    ex, (a, b) = jax.value_and_grad(E, (0, 1))(jnp.asarray(d), jnp.asarray(g))
    div = lambda F: CubicSpline(np.log(r), r ** 2 * F)(np.log(r), 1) / r ** 3
    v = np.asarray(a / W) - div(np.asarray(b / W))
    if form == "point":
        eL = np.asarray(jax.grad(lambda L: jnp.sum(e_x(d, g * g, tau, L, eta)))(jnp.asarray(lap)))
        v = v + div(CubicSpline(np.log(r), eL)(np.log(r), 1) / r)
    return float(ex), v


def main(path):
    out = {"scf": {}, "basis": {}, "eta": {}, "atoms": {}}
    at = Atom()
    fmt = lambda E, x, g, f, eta, a=at: {"E": E, "E_x": float(a.parts[f](x, eta)[3]), "gradient": g, "E_exact_density": float(a.vg[f](np.eye(a.nb)[0], eta)[0])}
    for f in ("point", "avg", "gauss"):
        out["scf"][f] = fmt(*at.scf(f, 0.0), f, 0.0)
    for f in ("avg", "gauss"):
        eta = out["eta"][f] = round(brentq(lambda x: at.scf(f, x)[0] + 0.5, -0.3, 0.3, xtol=1e-9), 5)
        out["scf"][f + "-H"] = fmt(*at.scf(f, eta), f, eta)
        out["basis"][f] = {f"{nb} functions, {n} points": Atom(nb, n).scf(f, eta)[0] for nb, n in ((8, 500), (20, 500), (14, 1000))}
    ion = Atom(Z=2.0)
    out["He+"] = {"point": ion.scf("point", 0.0)[0]} | {f + s: ion.scf(f, e)[0] for f in ("avg", "gauss") for s, e in (("", 0.0), ("-H", out["eta"][f]))}
    d, g, tau, lap = at.fields(np.eye(at.nb)[0])                      # the solved x on the exact density, where x = 2 r is exact
    out["shape"] = {"r": np.asarray(at.r).tolist()} | {f + s: np.asarray(shape(d, g * g, tau, smeared(f, at.r, at.w, d, g * g), e)).tolist()
                                                       for f in ("avg", "gauss") for s, e in (("", 0.0), ("-H", out["eta"][f]))}
    print(json.dumps({k: out[k] for k in ("eta", "scf", "basis", "He+")}, indent=1), flush=True)
    from pyscf import dft, gto, scf
    r = np.geomspace(1e-3, 14.0, 700); h = np.log(r[1] / r[0]); w = r * h; w[[0, -1]] *= 0.5
    for sym, spin, basis in (("He", 0, "unc-aug-cc-pvqz"), ("N", 3, "unc-aug-cc-pvtz"), ("Ne", 0, "unc-aug-cc-pvtz"), ("P", 3, "unc-aug-cc-pvtz"), ("Ar", 0, "unc-aug-cc-pvtz")):
        m = gto.M(atom=sym, spin=spin, basis=basis, verbose=0)
        mf = scf.UHF(m).run()
        P, K = mf.make_rdm1(), mf.get_k()
        ao = dft.numint.eval_ao(m, np.stack([0 * r, 0 * r, r], 1), deriv=2)
        res = {"reference": float(-0.5 * np.einsum("sij,sji", K, P)), "E_x": {}, "excess": {}}
        for f, e in (("point", 0.0), ("avg", 0.0), ("gauss", 0.0), ("avg-H", out["eta"]["avg"]), ("gauss-H", out["eta"]["gauss"])):
            ex, rough = 0.0, []
            for s in (0, 1):
                t = dft.numint.eval_rho(m, ao, P[s], xctype="MGGA", with_lapl=True)
                k = t[0] > 1e-9
                a = [x[k] for x in (r, w, t[0], t[3], t[5], t[4])]
                q, v = potential(f.split("-")[0], e, *a)
                v = v[(a[2] > 1e-4) & (a[0] > 0.05)]
                ex += q; rough.append(float(np.abs(np.diff(v)).sum() - abs(v[-1] - v[0])))
            res["E_x"][f], res["excess"][f] = ex, rough
        out["atoms"][sym] = res
        print(sym, " ".join(f"{f} {1e3 * (x - res['reference']):+.1f} ({'/'.join(f'{q:.2f}' for q in res['excess'][f])})" for f, x in res["E_x"].items()), flush=True)
    json.dump(out, open(path, "w"))


if __name__ == "__main__":
    main(sys.argv[1])
