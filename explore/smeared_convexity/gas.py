"""Uniform gas: response of the smeared Laplacian (ideal form) and the curvature it tolerates.    python gas.py OUT.json
Away from the saturation the width is proportional to 1/k_F, so N depends on k/k_F only and the largest tolerated curvature, in units of
1/(rho k_F^2), is one number for each c."""
import json
import sys

import numpy as np

CX = 0.75 * (3 / np.pi) ** (1 / 3)
S = 1 / 3                                                                     # sigma = (1/2) dlnA/dln rho
KAP = np.concatenate([np.linspace(1e-3, 12, 240001)])                         # k / k_F


def F0(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(x - 1) < 1e-9, 0.5, 0.5 + (1 - x * x) / (4 * x) * np.log(np.abs((1 + x) / (1 - x))))


def response(c, kap=KAP):
    y = kap ** 2 / (4 * c)
    N = (1 + S * y) * np.exp(-y)
    return y, N, -2 * y ** 2 * np.exp(-y) * (1 + S * (y - 2))                  # N, and Pi_L / A_u'


def largest(c):
    """rho k_F^2 h_L tolerated by the triplet, and where."""
    _, N, _ = response(c)
    g = 3 * KAP ** 4 * N ** 2 * F0(KAP / 2)
    i = np.argmax(g)
    return 1 / g[i], KAP[i]


def limits(c, rs, singlet, first):
    """Range of F''(0) at F'(0) = 0, or of F'(0) at F''(0) = 0, for e = e_x^LDA(rho) F(q), closed shell."""
    n = 3 / (4 * np.pi * rs ** 3); kf = (3 * np.pi ** 2 * n) ** (1 / 3)
    k = KAP * kf
    y, N, Pi = response(c)
    Ap = 2 * c * (3 * np.pi ** 2 * n) ** (2 / 3) / (3 * n / 2)
    t = -CX * n ** (4 / 3) / (4 * kf ** 2 * n)                                # e_L / F'
    base = kf ** 2 / (3 * n * F0(KAP / 2)) - 4 / 9 * CX * n ** (-2 / 3) + (4 * np.pi / k ** 2 if singlet else 0)
    slope = -2 * k ** 2 * N * (-t / (3 * n)) + t * Pi * Ap if first else N ** 2 * k ** 4 * (-CX * n ** (4 / 3)) / (4 * kf ** 2 * n) ** 2
    if base.min() <= 0:
        return None
    up = np.min(np.where(slope < 0, -base / np.where(slope < 0, slope, 1), np.inf))
    lo = np.max(np.where(slope > 0, -base / np.where(slope > 0, slope, 1), -np.inf))
    return [None if not np.isfinite(v) else float(v) for v in (lo, up)]


if __name__ == "__main__":
    out = {"damping": [], "curvature": [], "limits": []}
    for c in (1.0, 1.5, 2.0, 3.0):
        t, kc = largest(c)
        y, N, Pi = response(c)
        yy = np.linspace(0, 6, 600001)
        out["curvature"].append({"c": c, "rho_kF2_hL": t, "k_over_kF": kc, "rho_A_hL": t * c})
        out["damping"].append({"c": c, **{f"N{m}": float(np.interp(m, KAP, N)) for m in (1, 2, 3, 4)}, "max_Pi": float(np.abs(Pi).max())})
        print(out["curvature"][-1], out["damping"][-1])
    rule = 4 * 6.443 * np.max(yy * (1 + S * yy) ** 2 * np.exp(-2 * yy)); out["rule"] = float(rule)
    out["bound_kX"] = float(np.max(KAP ** 2 * 3 * F0(KAP / 2)))
    print("rule", rule, "max k^2 X/rho", out["bound_kX"])
    for c in (1.0, 1.5, 3.0):
        for rs in (1, 2, 3, 4, 5):
            r = {"c": c, "rs": rs, "F2_triplet": limits(c, rs, False, False)[1], "F2_singlet": limits(c, rs, True, False)[1], "F1_triplet": limits(c, rs, False, True)}
            out["limits"].append(r); print(r)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
