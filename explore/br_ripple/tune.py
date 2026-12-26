"""Onset r_s of the ripple instability of the uniform gas (first r_s with min_k R < -1, k >= 2 k_F) of both smeared forms as a function of
their one parameter, and the change of E_x of H and Ne against the point Laplacian.    python tune.py OUT.json"""
import json
import sys

import numpy as np

import analytic as an

np.seterr(all="ignore")


def rmin(form, rs):
    kf = (9 * np.pi / 4) ** (1 / 3) / rs
    return an.gas(form, rs, np.linspace(2 * kf, 14 * kf, 120)).min()


def onset(form):
    """R(k/k_F) is proportional to r_s (Proposition 2): from one density, checked at the onset."""
    rs = -4.0 / rmin(form, 4.0)
    if abs(rmin(form, rs) + 1) > 2e-3:
        raise RuntimeError(f"{form}: R is not proportional to r_s ({rmin(form, rs)} at r_s {rs})")
    return round(rs, 2)


rows = [{"form": "none", "onset": onset("none")}]
for form, name, values in (("avg", "LAM", (0.10, 0.15, 0.20)), ("gauss", "CG", (3.0, 2.0, 1.5, 1.0))):
    default = getattr(an, name)
    for v in values:
        setattr(an, name, v)
        a = an.atoms(("point", form))
        d = {k: a[k]["E_x"][form] - a[k]["E_x"]["point"] for k in a}
        rows.append({"form": form, "par": v, "chosen": v == default, "onset": onset(form), "dE": d})
        print(f"{form} {v:.2f}: onset r_s {rows[-1]['onset']}   dE_x to the point Laplacian (mHa): " + ", ".join(f"{k} {1e3 * x:+.1f}" for k, x in d.items()), flush=True)
    setattr(an, name, default)
print("no Laplacian response at all: onset", rows[0]["onset"])
json.dump(rows, open(sys.argv[1], "w"), indent=1)
