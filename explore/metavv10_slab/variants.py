"""metaVV10's potential in a vacuum: python variants.py N_TAIL point|smeared CASE_LIST OUT. The Al slab with the charge n^2/(n + N_TAIL) and omega_0 and y
from the point gradient of n or from the functional's own smeared orbital gradient."""
import sys

import numpy as np
from xchole.metavv10 import local

local.N_TAIL = float(sys.argv[1])
from xcsb.__main__ import main                                                                    # noqa: E402
from xcsb.planewave import metavv10 as M                                                          # noqa: E402


def smeared(self, spins):
    xp, cell = self.cell.xp, self.cell
    parts = [self.base.ingredients(x) for x in spins]
    (ga, ta, back_a), (gb, tb, back_b) = parts[0], parts[-1]
    g, t = ga + gb, ta + tb
    s = (g * g).sum(0)
    w = M.to_jax(xp, xp.full(cell.n, cell.w))
    d = [M.to_jax(xp, x) for x in (spins[0]["rho"], spins[-1]["rho"], s, s, t)]
    n, omega, kappa, J, _ = (M.from_jax(xp, x) for x in local.evaluate(self.p, w, d))
    V = self.pairs.integrals(n, omega, kappa, J if len(spins) == 2 else None)
    E, _, v = local.potential(self.p, w, d, M.to_jax(xp, V))
    vu, vd, vs, vw, vt = (M.from_jax(xp, x) / cell.w for x in v)
    out = []
    for v1, back in list(zip((vu, vd), (back_a, back_b)))[:len(spins)]:
        r, p, k = back(2 * (vs + vw) * g, vt)
        out.append((v1 + r, p, k))
    return float(E.sum()), out


if sys.argv[2] == "smeared":
    M.WithMetaVV10.nonlocal_part = smeared
sys.argv = [sys.argv[0], "run", "--list", sys.argv[3], "--out", sys.argv[4]] + ["--gpu"] * (sys.argv[5:] == ["gpu"])
sys.exit(main())
