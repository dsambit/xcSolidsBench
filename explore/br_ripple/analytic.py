"""Uniform-gas stability of the three Laplacians in plain capped BR exchange, and their effect on the hole in H and Ne.
    python analytic.py OUT.json
Gas: all orbitals times 1 + eps cos k.z; R(k) = (exchange + v_tau + Hartree) / kinetic; unstable where R < -1. The ripple of the
smeared Laplacian is T(k) (-k^2) d rho: T = (1 - e^-q)/q, q = k^2 w^2/2 (avg);  e^-x (1 + x rho q_s'/(2 q_s)), x = k^2/4A (gauss)."""
import json
import sys

import numpy as np

from smeared import GaussLaplacian
from xcsb.functional import get
from xcsb.functional.contract import PointInputs

BR = get("BR")
FORMS = ("point", "avg", "gauss")


def e(rho, gz, tau, lap):
    n = rho.size
    g = np.zeros((2, 3, n)); g[:, 2] = gz
    two = lambda a: np.stack([a, a])
    o = BR.evaluate(PointInputs(two(rho), g, two(tau), two(lap), np.zeros((2, 6, n))))
    return 0.5 * o.extra["e"], o                                   # per spin


def transfer(form, k, rho):
    if form == "point":
        return np.ones_like(k)
    if form == "avg":
        q = 0.5 * k ** 2 * 0.01 * (2 * rho) ** (-2 / 3)
        return -np.expm1(-q) / q
    op = GaussLaplacian.__new__(GaussLaplacian)
    qs, dq = op._width(np.array(rho))
    x = k ** 2 / (12 * qs)
    return np.exp(-x) * (1 + x * rho * dq / (2 * qs))


def gas(form, rs, k):
    rho = 3 / (8 * np.pi * rs ** 3)
    tau = 0.3 * (6 * np.pi ** 2) ** (2 / 3) * rho ** (5 / 3)
    th = np.linspace(0, 2 * np.pi, 16, endpoint=False)[None]
    T, k = transfer(form, k, rho)[:, None], k[:, None]
    eps = 1e-3 * rho ** (2 / 3) / np.maximum(k ** 2 * T, rho ** (2 / 3))
    d = 2 * eps * np.cos(th)
    o = [np.broadcast_to(a, d.shape).ravel() for a in (rho, 0.0, tau, 0.0)]
    dx = [(rho * d), (-2 * eps * k * np.sin(th) * rho), (tau * d), (-k ** 2 * T * rho * d)]
    e0, o0 = e(*o)
    two = sum(e(*[a + s * b.ravel() for a, b in zip(o, dx)])[0] - e0 for s in (1, -1)).reshape(d.shape).mean(1)
    kin = rho * k[:, 0] ** 2 / 4
    return ((two / (2 * eps[:, 0] ** 2) + 2 * np.pi / k[:, 0] ** 2 * 0.5 * (4 * rho) ** 2 / 2) / kin + o0.d_tau[0, 0])


def smear(form, r, w, d, tot):
    R, Rp = r[:, None], r[None]
    if form == "avg":
        a = tot ** (2 / 3)
        A = (a[:, None] + a[None]) / (4 * 0.01)
        pre = tot[None] ** (5 / 6)
    else:
        op = GaussLaplacian.__new__(GaussLaplacian)
        q = op._width(d)[0]
        A = 1.5 * (q[:, None] + q[None])
        pre = (A / np.pi) ** 1.5
    m, p = np.exp(-A * (R - Rp) ** 2), np.exp(-A * (R + Rp) ** 2)
    ang = np.pi / (A * R * Rp) * (m - p) * w[None] * Rp ** 2       # int over angles of exp(-A |r - r'|^2), times r'^2 dr'
    if form == "avg":
        K = pre * ang
        return 2 * ((K @ d) / K.sum(1) - d) * a / 0.01
    # int angles |r-r'|^2 e^{-A..} = -d/dA of the angular integral
    d2 = np.pi / (A * R * Rp) * (m * ((R - Rp) ** 2 + 1 / A) - p * ((R + Rp) ** 2 + 1 / A)) * w[None] * Rp ** 2
    return (pre * (4 * A ** 2 * d2 - 6 * A * ang)) @ d


def radial_grid(n=1500, a=6e-5, b=25.0):
    x, wx = np.polynomial.legendre.leggauss(n)
    lo, hi = np.log(a), np.log(b)
    r = np.exp(lo + 0.5 * (x + 1) * (hi - lo))
    return r, 0.5 * (hi - lo) * wx * r


def atoms():
    out = {}
    r, w = radial_grid()
    n = np.exp(-2 * r) / np.pi
    cases = {"H": (n, -2 * n, n / 2, (4 - 4 / r) * n, n, 1, -0.3125)}
    from pyscf import dft, gto, scf
    m = gto.M(atom="Ne", basis="unc-aug-cc-pvtz", verbose=0)
    mf = scf.RHF(m).run()
    ao = dft.numint.eval_ao(m, np.stack([0 * r, 0 * r, r], 1), deriv=2)
    t = dft.numint.eval_rho(m, ao, mf.make_rdm1(), xctype="MGGA", with_lapl=True) / 2
    ref = -0.25 * np.einsum("ij,ji", mf.get_k(), mf.make_rdm1())
    cases["Ne"] = (t[0], t[3], t[5], t[4], 2 * t[0], 2, float(ref))
    for name, (d, g, tau, lap, tot, ns, ref) in cases.items():
        row = {"reference": ref}
        prof = {}
        for form in FORMS:
            L = lap if form == "point" else smear(form, r, w, d, tot)
            row[form] = ns * float(np.sum(4 * np.pi * r ** 2 * w * e(d, g, tau, L)[0]))
            prof[form] = (L / d).tolist()
        out[name] = {"E_x": row, "r": r.tolist(), "L_over_n": prof}
    return out


if __name__ == "__main__":
    res = {"gas": []}
    for rs in (1.0, 2.07, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        kf = (9 * np.pi / 4) ** (1 / 3) / rs
        k = np.linspace(2 * kf, max(12.0, 14 * kf), 1500)               # above 2 k_F: the common-factor ripple's kinetic energy
        row = {"rs": rs, "k": k.tolist()}
        for f in FORMS:
            R = gas(f, rs, k)
            neg = np.nonzero(R < -1)[0]
            row[f] = {"R": R.tolist(), "min": float(R.min()), "k_min": float(k[R.argmin()]), "k_c": float(k[neg[0]]) if len(neg) else None}
        res["gas"].append(row)
        print(f"r_s {rs:5.2f}: " + "  ".join(f"{f}: k_c {row[f]['k_c'] and round(row[f]['k_c'], 2)} minR {row[f]['min']:.3f} at k {row[f]['k_min']:.2f}" for f in FORMS))
    res["atoms"] = atoms()
    for a, v in res["atoms"].items():
        print(a, {k: round(x, 5) for k, x in v["E_x"].items()})
        r = np.array(v["r"])
        for x in (0.05, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0):
            i = np.argmin(abs(r - x)); print(f"   r {r[i]:.2f} L/n " + " ".join(f"{f} {v['L_over_n'][f][i]:9.3f}" for f in FORMS))
    json.dump(res, open(sys.argv[1], "w"))
