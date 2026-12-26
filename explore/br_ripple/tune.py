"""Onset r_s of the ripple instability of the uniform gas (first r_s with min_k R < -1, k >= 2 k_F) for the "gauss" form as a function
of c and n_ref (k_ref^2 = (3 pi^2 n_ref)^(2/3)), and the price: E_x of H and Ne.    python tune.py OUT.json"""
import json
import sys

import numpy as np

import analytic as an
from smeared import GaussLaplacian

np.seterr(all="ignore")
_width = GaussLaplacian._width


def set_par(c, nref):
    GaussLaplacian.K_REF2 = (3 * np.pi ** 2 * nref) ** (2 / 3) if nref else 0.0
    GaussLaplacian._width = lambda self, rho: tuple(c / 3.0 * v for v in _width(self, rho))     # analytic.py has c = 3


def rmin(form, rs):
    kf = (9 * np.pi / 4) ** (1 / 3) / rs
    k = np.linspace(2 * kf, 14 * kf, 600)
    return an.gas(form, rs, k).min()


def onset(form):
    grid = np.concatenate([np.arange(0.5, 12, 0.25), np.arange(12, 60, 1.0)])
    prev = grid[0]
    for rs in grid:
        if rmin(form, rs) < -1:
            lo, hi = prev, rs
            for _ in range(18):
                m = 0.5 * (lo + hi)
                lo, hi = (lo, m) if rmin(form, m) < -1 else (m, hi)
            return round(0.5 * (lo + hi), 2)
        prev = rs
    return None


T0 = an.transfer
an.transfer = lambda form, k, rho: np.full_like(k, 1e-9) if form == "none" else T0(form, k, rho)
rows = [{"form": f, "onset": onset(f)} for f in ("point", "avg", "none")]
print("onset r_s: point %s, avg %s, no Laplacian response at all %s" % tuple(r["onset"] for r in rows))
for nref in (3e-3, 1e-3, 3e-4, 1e-4, 0.0):
    for c in (3.0, 2.0, 1.5, 1.0, 0.7, 0.5):
        set_par(c, nref)
        a = an.atoms()
        rows.append({"form": "gauss", "c": c, "n_ref": nref, "onset": onset("gauss"),
                     "H": a["H"]["E_x"]["gauss"], "Ne": a["Ne"]["E_x"]["gauss"], "H_point": a["H"]["E_x"]["point"], "Ne_point": a["Ne"]["E_x"]["point"]})
        r = rows[-1]
        print(f"n_ref {nref:7.0e} c {c:3.1f}: onset r_s {r['onset']}   dE_x to point Laplacian: H {1e3 * (r['H'] - r['H_point']):+.2f} mHa, Ne {1e3 * (r['Ne'] - r['Ne_point']):+.1f} mHa", flush=True)
json.dump(rows, open(sys.argv[1], "w"), indent=1)
