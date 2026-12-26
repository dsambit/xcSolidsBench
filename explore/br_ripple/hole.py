"""The capped Becke-Roussel hole itself: shape, enhancement, curvature of the energy with respect to the Laplacian.    python hole.py OUT.json
Everything is a function of t = Q / ((2/3) pi^(2/3) rho^(5/3)); lengths in units of rho^(-1/3)."""
import json
import sys

import numpy as np

from xcsb.functional.becke_roussel import C_E, C_U, CX_SPIN, F_MAX, SHARPNESS, X_CAP, _g, solve_x

cap = lambda x: X_CAP - np.logaddexp(0.0, SHARPNESS * (X_CAP - x)) / SHARPNESS
F = lambda x: C_E * _g(x)[0] / CX_SPIN                             # enhancement over LDA exchange


def hole(x, u):
    """-h/rho of the model hole with shape parameter x at rho = 1: exponential density a^3/(8 pi) e^(-a r), seen from the distance b = x/a."""
    a = (8 * np.pi) ** (1 / 3) * np.exp(x / 3); b = x / a
    m, p = a * np.abs(b - u), a * (b + u)
    return a / (16 * np.pi * b * u) * ((m + 1) * np.exp(-m) - (p + 1) * np.exp(-p))


def fpp(t, f, h=1e-3):
    """d2F/dt2 by a five-point formula with a step relative to the scale of t."""
    s = h * (1 + np.abs(t)); v = [f(t + i * s) for i in (-2, -1, 0, 1, 2)]
    return (-v[0] + 16 * v[1] - 30 * v[2] + 16 * v[3] - v[4]) / (12 * s ** 2)


def main():
    raw, capped = lambda t: F(solve_x(t)), lambda t: F(cap(solve_x(t)))
    gas = -4 * 0.3 * (6 * np.pi ** 2) ** (2 / 3) / 6 / C_U
    xg = float(solve_x(np.array([gas]))[0])
    out = {"X": X_CAP, "F_max": F_MAX, "t_gas": gas, "x_gas": xg, "F_gas": float(F(xg)), "cap_shift_gas": xg - float(cap(xg)),
           "t_cap": float((X_CAP - 2) * np.exp(2 * X_CAP / 3) / X_CAP), "F_at_Q0": float(F(2.0))}
    # checks of the model hole: on-top value, norm, curvature, Coulomb energy
    worst = 0
    for x in (0.3, xg, 2.0, 3.5, X_CAP):
        a = (8 * np.pi) ** (1 / 3) * np.exp(x / 3); b = x / a
        z, w = np.polynomial.legendre.leggauss(200)
        seg = [(0, b), (b, b + 45 / a)]
        U = np.concatenate([0.5 * (q - p) * (z + 1) + p for p, q in seg]); W = np.concatenate([0.5 * (q - p) * w for p, q in seg])
        h = hole(x, U); s = 1e-2 * min(b, 1 / a)
        top = hole(x, np.array([s, 2 * s])); q = (top[1] - top[0]) / (3 * s * s)
        t = (x - 2) * np.exp(2 * x / 3) / x
        err = (np.sum(4 * np.pi * U ** 2 * h * W) - 1, top[0] - q * s * s - 1, (q - C_U * t) / (1 + abs(C_U * t)),
               -0.5 * np.sum(4 * np.pi * U * h * W) / (C_E * _g(x)[0]) - 1)
        print(f"x {x:6.3f}: norm {err[0]:.1e} on-top {err[1]:.1e} curvature {err[2]:.1e} energy {err[3]:.1e}"); worst = max(worst, *map(abs, err[:2] + err[3:]))
    out["check"] = worst
    t = np.linspace(-8, 8, 641)
    out["curvature"] = {"t": t.tolist(), "rho2_eLL": (CX_SPIN * fpp(t, capped) / (6 * C_U) ** 2).tolist()}
    fine = np.concatenate([-np.geomspace(1e4, 10, 4000), np.linspace(-10, 10, 40001)[1:-1], np.geomspace(10, 3e3, 4000)])
    for n, f in (("raw", raw), ("capped", capped)):
        v = fpp(fine, f); i = np.nonzero(np.diff(np.sign(v)))[0]                      # F'' > 0 (energy concave) only below the first of them
        out["inflections_" + n] = fine[i].tolist(); print(n, "sign changes of F'' at t =", fine[i], "F'' at the ends", v[0], v[-1])
    out["x_inflection"] = float(solve_x(np.array([out["inflections_raw"][0]]))[0])
    x = np.linspace(0.05, 14, 560)
    out["Fx"] = {"x": x.tolist(), "raw": F(x).tolist(), "capped": F(cap(x)).tolist()}
    out["Fpp_gas"] = float(fpp(np.array([gas]), capped)[0])
    # e_LL = CX_SPIN rho^(4/3) F'' / (6 C_U rho^(5/3))^2, so rho^2 e_LL is one number
    out["rho2_eLL_gas"] = CX_SPIN * out["Fpp_gas"] / (6 * C_U) ** 2
    u = np.linspace(1e-3, 1.6, 640)
    out["hole"] = {"u": u.tolist(), **{str(k): hole(k, u).tolist() for k in (round(xg, 6), 2.0, 4.0)}}
    # hydrogen: x = 2 r exactly
    r = np.linspace(0, 15, 150001)[1:]; n = np.exp(-2 * r) / np.pi
    ex = lambda x: float(np.sum(4 * np.pi * r ** 2 * C_E * n ** (4 / 3) * _g(x)[0]) * (r[1] - r[0]))
    out["H"] = {"raw": ex(2 * r), "capped": ex(cap(2 * r)), "r_cap": X_CAP / 2, "outside": float(np.exp(-X_CAP) * (1 + X_CAP + X_CAP ** 2 / 2))}
    json.dump(out, open(sys.argv[1], "w"))
    print({k: v for k, v in out.items() if not isinstance(v, dict)}, out["H"])


if __name__ == "__main__":
    main()
