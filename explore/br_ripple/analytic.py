"""Uniform-gas stability of the point Laplacian and the two smeared ones in plain capped BR exchange, and their effect on the hole in H and Ne.
    python analytic.py OUT.json
Gas: all orbitals times 1 + eps cos k.z, normalized; R(k) = (change of exchange and Hartree energy) / (change of the kinetic
energy); unstable where R < -1. "none": the Laplacian does not respond to the ripple at all."""
import json
import sys

import numpy as np

from smeared import FORMS as PAR, GaussLaplacian
from xcsb.functional.becke_roussel import BeckeRoussel
from xcsb.functional.contract import PointInputs

BR = BeckeRoussel("BR")
np.seterr(divide="ignore", invalid="ignore", over="ignore")          # empty far tails
FORMS = ("point", "avg", "gauss")
LAM, CG = PAR["BR-avg"][1], PAR["BR-gauss"][1]                       # lambda of form 1, c of form 2


def e(rho, gz, tau, lap):
    n = rho.size
    g = np.zeros((2, 3, n)); g[:, 2] = gz
    two = lambda a: np.stack([a, a])
    o = BR.evaluate(PointInputs(two(rho), g, two(tau), two(lap), np.zeros((2, 6, n))))
    return 0.5 * o.extra["e"], o                                   # per spin


def width(form, rho, dr):
    """a = 1/w^2 (avg, times lam^2) or kappa^2 (gauss) from one spin density and the size of its gradient; without the numerical floors."""
    if form == "avg":
        return (2 * rho) ** (2 / 3)
    return GaussLaplacian.width(rho, np.square(dr), 1e-40)[0]


def rippled(form, rho0, k, eps, nz=16, nq=121):
    """Fields of the gas with all orbitals times (1 + eps cos k z) / sqrt(1 + eps^2/2), k >= 2 k_F, on nz points of one period; the
    smeared Laplacian from its definition (the integral over x' and y' is done analytically, the one over z' by the trapezoid rule)."""
    tau0 = 0.3 * (6 * np.pi ** 2) ** (2 / 3) * rho0 ** (5 / 3)
    z = np.arange(nz) * 2 * np.pi / nz / k
    rho = lambda u: rho0 * (1 + eps * np.cos(k * u)) ** 2 / (1 + eps ** 2 / 2)
    c, s, nn = np.cos(k * z), np.sin(k * z), 1 + eps ** 2 / 2
    r, dr = rho(z), -2 * eps * k * s * rho0 * (1 + eps * c) / nn
    tau = (tau0 * (1 + eps * c) ** 2 + 0.5 * rho0 * (eps * k * s) ** 2) / nn
    if form == "none":
        return r, dr, tau, np.zeros_like(z)
    if form == "point":
        return r, dr, tau, rho0 * (-2 * eps * k ** 2 * c - 2 * eps ** 2 * k ** 2 * np.cos(2 * k * z)) / nn
    a, f = width(form, r, dr), 0.25 / LAM ** 2 if form == "avg" else 0.5 * CG           # Gaussian exponent f (a + a')
    ext = 7.5 / np.sqrt(f * (a + width(form, np.array(rho0 * (1 - eps) ** 2), 0.0)))
    d = ext * np.linspace(-1, 1, nq)[:, None]                   # quadrature points relative to z
    rp = rho(z + d)
    b = width(form, rp, 2 * eps * k * np.sin(k * (z + d)) * rho0 * (1 + eps * np.cos(k * (z + d))) / nn)
    if form == "avg":
        K = rp ** (5 / 6) / (a + b) * np.exp(-f * (a + b) * d ** 2)     # 1/(a + b): the x', y' integral
        return r, dr, tau, 2 * a / LAM ** 2 * ((K * rp).sum(0) / K.sum(0) - r)
    A = f * (a + b)
    h = 2 * ext / (nq - 1)
    return r, dr, tau, h * (np.sqrt(A / np.pi) * (4 * A ** 2 * d ** 2 - 2 * A) * np.exp(-A * d ** 2) * (rp - r)).sum(0) + r * h * (
        np.sqrt(A / np.pi) * (4 * A ** 2 * d ** 2 - 2 * A) * np.exp(-A * d ** 2)).sum(0)


def gas(form, rs, k):
    """R(k) from the full energy of the rippled gas (nothing expanded): (E(eps) - E(0) - kinetic) / kinetic, exchange and Hartree."""
    rho0 = 3 / (8 * np.pi * rs ** 3)
    eps = 2e-3 * np.minimum(1.0, rho0 ** (2 / 3) / k ** 2 * 10)
    f = [rippled(form, rho0, q, x * s) for q, x in zip(k, eps) for s in (1, -1)] + [rippled(form, rho0, k[0], 0.0)]
    v = e(*[np.concatenate(c) for c in zip(*f)])[0].reshape(len(f), -1).mean(1)
    de = 0.5 * (v[:-1:2] + v[1:-1:2]) - v[-1]
    return (de / eps ** 2 + 8 * np.pi * rho0 ** 2 / k ** 2) / (rho0 * k ** 2 / 4)


def smear(form, r, w, d, g):
    """The smeared Laplacian of a spherical spin density d with radial derivative g."""
    R, Rp = r[:, None], r[None]
    a = width(form, d, g)
    if form == "avg":
        A = 0.25 / LAM ** 2 * (a[:, None] + a[None])
        pre = (2 * d[None]) ** (5 / 6)
    else:
        A = 0.5 * CG * (a[:, None] + a[None])
        pre = (A / np.pi) ** 1.5
    m, p = np.exp(-A * (R - Rp) ** 2), np.exp(-A * (R + Rp) ** 2)
    ang = np.pi / (A * R * Rp) * (m - p) * w[None] * Rp ** 2       # int over angles of exp(-A |r - r'|^2), times r'^2 dr'
    if form == "avg":
        K = pre * ang
        return 2 * ((K @ d) / K.sum(1) - d) * a / LAM ** 2
    # int angles |r-r'|^2 e^{-A..} = -d/dA of the angular integral
    d2 = np.pi / (A * R * Rp) * (m * ((R - Rp) ** 2 + 1 / A) - p * ((R + Rp) ** 2 + 1 / A)) * w[None] * Rp ** 2
    return (pre * (4 * A ** 2 * d2 - 6 * A * ang)) @ d


def radial_grid(n=1500, a=6e-5, b=25.0):
    x, wx = np.polynomial.legendre.leggauss(n)
    lo, hi = np.log(a), np.log(b)
    r = np.exp(lo + 0.5 * (x + 1) * (hi - lo))
    return r, 0.5 * (hi - lo) * wx * r


def atoms(forms=FORMS):
    out = {}
    r, w = radial_grid()
    n = np.exp(-2 * r) / np.pi
    cases = {"H": (n, -2 * n, n / 2, (4 - 4 / r) * n, 1, -0.3125)}
    from pyscf import dft, gto, scf
    m = gto.M(atom="Ne", basis="unc-aug-cc-pvtz", verbose=0)
    mf = scf.RHF(m).run()
    ao = dft.numint.eval_ao(m, np.stack([0 * r, 0 * r, r], 1), deriv=2)
    t = dft.numint.eval_rho(m, ao, mf.make_rdm1(), xctype="MGGA", with_lapl=True) / 2
    ref = -0.25 * np.einsum("ij,ji", mf.get_k(), mf.make_rdm1())
    cases["Ne"] = (t[0], t[3], t[5], t[4], 2, float(ref))
    for name, (d, g, tau, lap, ns, ref) in cases.items():
        row = {"reference": ref}
        prof = {}
        for form in forms:
            L = lap if form == "point" else smear(form, r, w, d, g)
            row[form] = ns * float(np.sum(4 * np.pi * r ** 2 * w * e(d, g, tau, L)[0]))
            prof[form] = [None if not np.isfinite(v) else float(v) for v in L / d]
        out[name] = {"E_x": row, "r": r.tolist(), "L_over_n": prof}
    return out


if __name__ == "__main__":
    res = {"gas": []}
    for rs in (1.0, 2.07, 3.0, 4.0, 5.0, 8.0, 15.0, 20.0):
        kf = (9 * np.pi / 4) ** (1 / 3) / rs
        k = np.linspace(2 * kf, max(12.0, 14 * kf) if rs < 9 else 40 * kf, 600)               # above 2 k_F: the common-factor ripple's kinetic energy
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
        for x in (0.05, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0):
            i = np.argmin(abs(r - x)); print(f"   r {r[i]:.2f} L/n " + " ".join(f"{f} {v['L_over_n'][f][i]:9.3f}" for f in FORMS))
    json.dump(res, open(sys.argv[1], "w"))
