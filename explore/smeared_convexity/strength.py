"""How strongly should |grad rho|^2 / rho^2 enter the width?  kappa^2 = k_F^2 + nu |grad rho|^2 / rho^2, A = (c/2)(kappa^2 + kappa'^2).
Capped BR exchange of spherical atoms on fixed densities: exchange potential (multiplicative part), its roughness, energy, tail.
    python strength.py OUT.json"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline

from atoms import br, dA, on_axis, radial_grid, shell, uhf
from planar import XC

NUS = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0)


def a_nu(rho, w, c, nu, floor=1e-7):
    n = rho + floor
    y = ((6 * jnp.pi ** 2 * n) ** (2 / 3) + nu * w ** 2 / n ** 2) / XC
    return -0.5 * c * XC * jnp.expm1(-(y + y ** 2 / 2 + y ** 3 / 3))


def potential(rho, w, tau, lap, r, wq, c, nu, point=False):
    """v = e_rho + (terms through L) - div(...), radial; energy per spin; L; the part of the divergence that comes from the width."""
    E = lambda v: br(v[0], v[1] ** 2, v[2], v[3])
    if not point:
        a = a_nu(rho, w, c, nu)
        A = jnp.asarray(a[:, None] + a[None])
        f = lambda B: shell(B, r, wq)
        K, K1 = np.asarray(f(A)), np.asarray(dA(f, A))
        L = K @ rho
    else:
        L = lap
    g = np.asarray(jax.vmap(jax.grad(E))(jnp.stack([jnp.asarray(x) for x in (rho, w, tau, L)], 1)))
    e = np.asarray(jax.vmap(E)(jnp.stack([jnp.asarray(x) for x in (rho, w, tau, L)], 1)))
    div = lambda F: CubicSpline(np.log(r), r ** 2 * F)(np.log(r), 1) / r ** 3
    v = g[:, 0] - div(g[:, 1])
    dv = 0 * v
    if point:
        eL = CubicSpline(np.log(r), g[:, 3])
        v = v + div(eL(np.log(r), 1) / r)
    else:
        ar = np.asarray(jax.vmap(jax.grad(a_nu), (0, 0, None, None))(jnp.asarray(rho), jnp.asarray(w), c, nu))
        aw = np.asarray(jax.vmap(jax.grad(a_nu, 1), (0, 0, None, None))(jnp.asarray(rho), jnp.asarray(w), c, nu))
        P = g[:, 3] * (K1 @ rho) + rho * (K1 @ g[:, 3])
        dv = -div(P * aw)
        v = v + K @ g[:, 3] + P * ar + dv
    return v, float((4 * np.pi * r ** 2 * wq * e).sum()), L, dv


if __name__ == "__main__":
    out = {"nus": NUS, "atoms": {}}
    r, wq = radial_grid(700, 1e-3, 14.0)
    d = np.exp(-2 * r) / np.pi
    cases = {"H": (d, -2 * d, d / 2, (4 - 4 / r) * d)}
    for at, sp, lab, s in (("N", 3, "N maj.", 0), ("N", 3, "N min.", 1), ("Ne", 0, "Ne", 0), ("P", 3, "P min.", 1), ("Ar", 0, "Ar", 0)):
        m, c, o = uhf(at, sp)
        x = on_axis(m, c[s], o[s], r)
        cases[lab] = (x[0].sum(1), x[1].sum(1), x[3].sum(1), x[2].sum(1))
    for lab, (rho, w, tau, lap) in cases.items():
        k = rho > 1e-7
        R, W = r[k], wq[k]
        arr = [x[k] for x in (rho, w, tau, lap)]
        rows = {}
        sel = (arr[0] > 1e-4) & (R > 0.05)
        weight = 4 * np.pi * R ** 2 * W * arr[0]
        for c in (1.5,):
            for nu in NUS:
                v, e, L, dv = potential(*arr, R, W, c, nu)
                dvdr = CubicSpline(np.log(R), v)(np.log(R), 1) / R
                turns = int((np.diff(np.sign(dvdr[sel])) != 0).sum())
                rows[f"{c}_{nu}"] = {"E": e, "tv": float(np.sum(np.abs(np.diff(v[sel])))), "net": float(abs(v[sel][-1] - v[sel][0])), "turns": turns,
                                     "dv": float(np.sqrt((weight * dv ** 2).sum() / weight.sum())), "dvmax": float(np.abs(dv[sel]).max()), "v": v.tolist(),
                                     "tail": {f"1e-{m}": float((L / arr[3])[np.argmin(np.abs(np.log(arr[0] * 10 ** m)))]) for m in (4, 5, 6)}}
                print(f"{lab:7s} c {c} nu {nu:4.2f}  E {e:10.5f}  excess variation of v {rows[f'{c}_{nu}']['tv'] - rows[f'{c}_{nu}']['net']:8.4f}  turning points {turns}"
                      f"  width-gradient term rms {rows[f'{c}_{nu}']['dv']:7.4f} max {rows[f'{c}_{nu}']['dvmax']:7.4f}  L/lap at rho=1e-5 {rows[f'{c}_{nu}']['tail']['1e-5']:6.2f}")
        v, e, L, _ = potential(*arr, R, W, 0, 0, point=True)
        print(f"{lab:7s} point      E {e:10.5f}  excess variation {np.sum(np.abs(np.diff(v[sel]))) - abs(v[sel][-1] - v[sel][0]):8.4f}")
        out["atoms"][lab] = {"r": R.tolist(), "rho": arr[0].tolist(), "rows": rows, "E_point": e, "v_point": v.tolist()}
    json.dump(out, open(sys.argv[1], "w"))
