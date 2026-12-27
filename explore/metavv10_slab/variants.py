"""metaVV10 whose gap does not close between two surfaces: python variants.py GATE ETA CASE_LIST OUT [gpu].
    omega_0^2 = 4 pi n/3 + C X^2,   X = |grad n|^2/n^2 + 8 ETA (tau - tau_W)/n A,      e_loc = beta n/(1 + y + D) (1 - (J^2 + J^4)/2)
    a = (tau - tau_W)/(tau_UEG + tau_W/2),   D = (1 - a^2)^2/(1 + a^2) + (tau_W/tau_UEG)^2: 0 in the uniform gas, of fourth order in gradients
    GATE D: A = D/(1 + D);   GATE a: A = a^2 (1 - a^2)^2/(1 + a^2)^3;   both 0 in the uniform gas to fourth order, 1 where a is large
tau and the gradient in tau_W are the functional's own (smeared for SCH-SI), for closed shells too; the gradient in |grad n|^2/n^2 and y is the point one."""
import sys

import jax.numpy as jnp
from xchole.metavv10 import local

GATE, ETA = sys.argv[1], float(sys.argv[2])
assert GATE in ("D", "a"), GATE


def fields(p, nu, nd, s, sw, t):
    b, C = p
    n = nu + nd
    m = n + local.TINY
    z = (nu - nd) / m
    tw = sw / (8 * m)
    gas = 0.3 * (6 * jnp.pi ** 2) ** (2 / 3) * ((nu + local.TINY) ** (5 / 3) + (nd + local.TINY) ** (5 / 3))
    a2, q = ((t - tw) / (gas + 0.5 * tw)) ** 2, tw / gas
    D = (1 - a2) ** 2 / (1 + a2) + q * q
    A = D / (1 + D) if GATE == "D" else a2 * (1 - a2) ** 2 / (1 + a2) ** 3
    X = s / (m * m) + 8 * ETA * (t - tw) / m * A
    J = z ** 3 * (1 - a2) ** 2 / (1 + a2 ** 3)
    J2, k73 = J * J, m ** (7 / 3)
    e = (3 / (b * b)) ** 0.75 / 32 * n * k73 / (k73 * (1 + D) + local.LAMBDA * b * s) * (1 - 0.5 * (J2 + J2 * J2))
    return n, jnp.sqrt(4 * jnp.pi / 3 * m + C * X * X), 1.5 * jnp.pi * b * (m / (9 * jnp.pi)) ** (1 / 6), J, e


local.fields = fields                       # before the first trace
from xcsb.__main__ import main                                                                    # noqa: E402
from xcsb.planewave import metavv10 as M                                                          # noqa: E402


def nonlocal_part(self, spins):
    xp, cell = self.cell.xp, self.cell
    parts = [self.base.ingredients(x) for x in spins]
    g, t = parts[0][0] + parts[-1][0], parts[0][1] + parts[-1][1]
    grad = cell.grad(spins[0]["rho"] + spins[-1]["rho"])
    w = M.to_jax(xp, xp.full(cell.n, cell.w))
    d = [M.to_jax(xp, x) for x in (spins[0]["rho"], spins[-1]["rho"], (grad * grad).sum(0), (g * g).sum(0), t)]
    n, omega, kappa, J, _ = (M.from_jax(xp, x) for x in local.evaluate(self.p, w, d))
    V = self.pairs.integrals(n, omega, kappa, J if len(spins) == 2 else None)
    E, _, v = local.potential(self.p, w, d, M.to_jax(xp, V))
    vu, vd, vs, vw, vt = (M.from_jax(xp, x) / cell.w for x in v)
    v_s, out = -2 * cell.div(vs * grad), []
    for v1, part in zip((vu, vd), parts):
        r, p, k = part[2](2 * vw * g, vt)
        out.append((v1 + v_s + r, p, k))
    return float(E.sum()), out


M.WithMetaVV10.nonlocal_part = nonlocal_part
if __name__ == "__main__":
    sys.argv = [sys.argv[0], "run", "--list", sys.argv[3], "--out", sys.argv[4]] + ["--gpu"] * (sys.argv[5:] == ["gpu"])
    sys.exit(main())
