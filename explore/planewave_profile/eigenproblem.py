"""python -m xcsb.planewave with another treatment of the linear eigenvalue problem or of the mixing: does the compressed gradient operator slow down
the self-consistency? VARIANT (environment), parts joined by '-':

    once      the solver as it is: W compressed once per step, exact on the bands of the last step only
    anchored  compressed again on the new bands until the residual with the FULL H is below the threshold (at most 5 times per step)
    full      the full H in every Davidson step
    deep      Anderson history of 20 steps instead of 8
    last      the width a from the last density instead of a mixed one
    metric    Anderson's inner product with V's residual weighted as the density responds to it, 1/(1 + q^2/(2 k_F)^2) (k_F of Al); the norm that
              decides convergence is unchanged
    floorX    X (bohr^-2) added to the exponent of the total density's filter (correlation); the spin densities' filters unchanged
    nu0       no gradient in that exponent
    all       floorX and nu0 act on every width (the spin densities' filters and the smeared orbital gradients too)
    spin      floorX and nu0 act on the spin densities' filters too, not on the smeared orbital gradients
    brsum     the BR hole of the strong-coupling target reads L_up + L_down (the Laplacian of the exchange) instead of the total density's filter: for one
              electron it is then the exchange hole itself, whatever the total density's filter is
    sheetX    the onset of the sheet mass (jax_sc.slab_B) smoothed over X |M| as well, M = -grad grad ln n (scale-covariant)
    drop      DIAGNOSIS ONLY, not a derivative of the energy: without the potential -div(de/dgrad) of the width of the total density's filter

Every step prints the largest residual of the occupied states with the full H at the potential of the step ('true'), the largest error of their Ritz
values, the number of solves, the shares of the potential's residual and the seconds of these diagnostics (contained in 'eigen')."""
import os

import numpy as np

from xchole.core import gaussian_filter as GF
from xcsb.planewave import kernels as K
from xcsb.planewave import solver as S
from xcsb.planewave.__main__ import main

V = os.environ["VARIANT"].split("-")
A0 = sum(float(v[5:]) for v in V if v.startswith("floor"))
SHEET = sum(float(v[5:]) for v in V if v.startswith("sheet"))
NU = 0.0 if "nu0" in V else None                                   # None: the model's value
ALL = "all" in V
V = [v for v in V if not v.startswith(("floor", "sheet")) and v not in ("nu0", "all")]
assert set(V) <= {"once", "anchored", "full", "deep", "last", "metric", "drop", "spin", "brsum"}
D = {}


def reset():
    D.update(true=0.0, ritz=0.0, solves=0, t=0.0)


reset()
solve, step, shares = S.System.solve, S.Anderson.step, S.Anderson.shares


def new_solve(self, o, s, pot, tol, steps, nocc):
    if "full" in V:
        self.hamiltonian = lambda o, c, pot: lambda x: self.apply(o, x, pot)
    for n in range(5 if "anchored" in V and pot["vp"] is not None else 1):
        e, r, it = solve(self, o, s, pot, tol, steps, nocc)
        if it == 0:                                             # the first residual of a solve is that of the full H: W is exact on its start
            break
    t, a, xp = self.now(), self.applied, self.cell.xp
    c = o.c[s][:nocc]
    h = self.apply(o, c, pot)
    R = h - xp.asarray(e[:nocc])[:, None] * c
    D["true"] = max(D["true"], float(xp.sqrt((xp.abs(R) ** 2).sum(1)).max()))
    D["ritz"] = max(D["ritz"], float(xp.abs((c.conj() * R).sum(1).real).max()))
    D["solves"] = max(D["solves"], n + 1)
    self.applied = a
    D["t"] += self.now() - t
    return e, r, it


def metric_step(self, x, r, w, rho):
    """Anderson.step with the metric of the density's response for V."""
    c, xp = self.sys.cell, self.sys.cell.xp
    soft = lambda d: xp.stack([xp.concatenate([c.to_r(c.to_q(y[0]) / xp.sqrt(1 + c.q2 / 1.85 ** 2))[None], y[1:]]) for y in d])     # noqa: E731
    self.X, self.R = (self.X + [x])[-self.depth - 1:], (self.R + [r])[-self.depth - 1:]
    x, r = x.copy(), r.copy()
    if len(self.X) > 1:
        dR, s = [soft(r - y) for y in self.R[:-1]], soft(r)
        M = np.array([[float((w * a * b).sum()) for b in dR] for a in dR])
        d = np.sqrt(np.diag(M))
        g = np.linalg.lstsq(M / d / d[:, None], np.array([float((w * a * s).sum()) for a in dR]) / d, rcond=1e-10)[0] / d
        for k, X, R in zip(g, self.X[:-1], self.R[:-1]):
            x, r = x - k * (self.X[-1] - X), r - k * (self.R[-1] - R)
    up = r[:, 0].mean(0)
    r[:, 0] += S.local_thomas_fermi(c, rho, up) - up
    return x + self.beta * r


def new_step(self, x, r, w, rho):
    if "metric" in V:
        return metric_step(self, x, r, w, rho)
    if "last" not in V:
        return step(self, x, r, w, rho)
    a, r = x[:, 5] + r[:, 5], r.copy()
    r[:, 5] = 0
    out = step(self, x, r, w, rho)
    out[:, 5] = a
    return out


def where(cell, r, rho):
    """The density-weighted square of V's residual: by |q| (the residual cut into shells, cross terms left out), the part constant along the
    surface, and by density."""
    q, c = cell.xp.sqrt(cell.q2), cell.to_q(r)
    d = lambda f: float((rho * f * f).sum())                                                                     # noqa: E731
    edges = [0, 0.3, 0.8, 1.5, 3, 6, 10, 1e9]
    b = [d(cell.to_r(c * ((q >= lo) & (q < hi)))) for lo, hi in zip(edges, edges[1:])]
    flat = d(cell.to_r(c * cell.xp.asarray((cell.m[0] == 0) & (cell.m[1] == 0)))) / d(r)
    n = [d(r * ((rho >= lo) & (rho < hi))) / d(r) for lo, hi in ((0, 1e-3), (1e-3, 1e-2), (1e-2, 5e-2), (5e-2, 1), (1, 1e9))]
    rms = [float(cell.xp.sqrt((r * r * m).sum() / cell.xp.maximum(m.sum(), 1))) for m in ((rho >= lo) & (rho < hi) for lo, hi in ((0, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 1e9)))]
    g = lambda v: " ".join(f"{float(x):.2f}" for x in v)                                                         # noqa: E731
    print(f"     V by |q| < .3 .8 1.5 3 6 10: {g([x / sum(b) for x in b])}  plane-constant {flat:.2f}  by density < 1e-3 1e-2 5e-2 1: {g(n)}  unweighted rms, density < 1e-4 1e-3 1e-2: " + " ".join(f"{x:.0e}" for x in rms), flush=True)


def new_shares(self, r, w, rho):
    s = shares(self, r, w, rho)
    if "deep" in V:
        self.depth = 20
    print(f"     true {D['true']:.1e} Ha  ritz {D['ritz']:.1e}  solves {D['solves']}  shares " + " ".join(f"{k} {v:.2f}" for k, v in s.items()) + f"  diagnostics {D['t']:.2f} s", flush=True)
    where(self.sys.cell, r[0, 0], rho)
    reset()
    return s


adjoint, forward, width_grad = K.DensityFilter.adjoint, K.DensityFilter.forward, K.width_grad


def changed(f):
    """The model's width function f with the constant A0 and the gradient's share NU."""
    def g(*args):
        nu = GF.NU_WIDTH
        GF.NU_WIDTH = nu if NU is None else NU
        try:
            out = f(*args)
        finally:
            GF.NU_WIDTH = nu
        return (out[0] + A0,) + out[1:] if isinstance(out, tuple) else out + A0
    return g


def new_forward(self, rho, grad, first=False):
    K.width_grad = changed(width_grad) if first or ALL or "spin" in V else width_grad
    try:
        return forward(self, rho, grad, first)
    finally:
        K.width_grad = width_grad


def smooth_slab_B(k, p2, q, trM, M2, e=None):
    """jax_sc.slab_B with d2 = (SHEET_EPS k^2)^2 + SHEET^2 M2."""
    jnp, F, e = SC.jnp, SC.flat_hole, SC.HESS_EPS if e is None else e
    k2 = k * k
    kpk = 2.0 * M2 * trM / (trM * trM + M2 + (e * k2) ** 2)
    kn = (q + e * k2 * kpk) / (p2 + e * k2)
    d2 = (F.SHEET_EPS * k2) ** 2 + SHEET ** 2 * M2
    neg = 0.5 * (-kn + jnp.sqrt(kn * kn + d2)) * kn * kn / (kn * kn + d2)
    G = neg * neg / (kn * kn + 0.5 * (trM - kn) ** 2 + (e * k2) ** 2)
    s2 = G * neg + F.SHEET_FLOOR * k2
    return k / jnp.sqrt(s2), p2 / s2


if SHEET:
    from xchole.sch_si import jax_sc as SC
    SC.slab_B = smooth_slab_B
if "brsum" in V:
    from xchole.sch_si import exchange as XC
    from xchole.sch_si import jax_si as SI
    target, ex_density = SI.target_jax, XC.ex_density_reduced

    def target_brsum(ru, rd, gu, gd, lu, ld, *args, **kw):
        first = [True]

        def ex(n, g, t, l, *rest):                                              # the target's first exchange hole is the BR hole of n
            l, first[0] = (lu + ld if first[0] else l), False
            return ex_density(n, g, t, l, *rest)
        XC.ex_density_reduced = ex
        try:
            return target(ru, rd, gu, gd, lu, ld, *args, **kw)
        finally:
            XC.ex_density_reduced = ex_density
    SI.target_jax = target_brsum
if ALL:
    GF.width, GF.width_grad = changed(GF.width), changed(GF.width_grad)


def new_adjoint(self, state, e):
    v, g = adjoint(self, state, e)
    return v, (0 * g if "drop" in V and len(e) == 9 else g)                      # nine rows: the total density (first and second derivatives)


K.DensityFilter.adjoint, K.DensityFilter.forward = new_adjoint, new_forward
S.System.solve, S.Anderson.step, S.Anderson.shares = new_solve, new_step, new_shares
main()
