"""python -m xcsb.planewave with another treatment of the linear eigenvalue problem or of the mixing: does the compressed gradient operator slow down
the self-consistency? VARIANT (environment), parts joined by '-':

    once      the solver as it is: W compressed once per step, exact on the bands of the last step only
    anchored  compressed again on the new bands until the residual with the FULL H is below the threshold (at most 5 times per step)
    full      the full H in every Davidson step
    deep      Anderson history of 20 steps instead of 8
    last      the width a from the last density instead of a mixed one

Every step prints the largest residual of the occupied states with the full H at the potential of the step ('true'), the largest error of their Ritz
values, the number of solves, the shares of the potential's residual and the seconds of these diagnostics (contained in 'eigen')."""
import os

from xcsb.planewave import solver as S
from xcsb.planewave.__main__ import main

V = os.environ["VARIANT"].split("-")
assert set(V) <= {"once", "anchored", "full", "deep", "last"}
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


def new_step(self, x, r, w, rho):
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


S.System.solve, S.Anderson.step, S.Anderson.shares = new_solve, new_step, new_shares
main()
