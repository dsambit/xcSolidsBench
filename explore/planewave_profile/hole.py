"""Where the time of the delocalization hole goes in one SCF step: the parts of its evaluation at the density of a few iterations, best of three, device finished after each.

    python hole.py "OH-4H2O SCH-SI+delocalization()+metaVV10(6.28099,5.66264) 100 maxiter=3" ..."""
import sys

import numpy as np
from nonlocalxcpw.solver import scf

from xcsb.bench.cases import parse
from xcsb.bench.run import build


def main(line):
    import cupy as xp
    import jax
    case = parse(line)[0]
    s = build(case, xp)
    r = scf(s, tol=case.tol, maxiter=case.maxiter, log=print)
    spins, hole = r["fields"], s.xc.base
    clock, open_, total = {}, [], {}

    def timed(obj, name, label):
        f = getattr(obj, name)

        def g(*a, **k):
            t = s.now()
            open_.append(0.0)
            out = f(*a, **k)
            jax.block_until_ready(out)
            dt = s.now() - t
            inner = open_.pop()
            if open_:
                open_[-1] += dt
            clock[label] = clock.get(label, 0.0) + dt - inner
            return out
        setattr(obj, name, g)
    a, d = hole.averages, hole.term
    for obj, name, label in ((s.xc, "nonlocal_part", "metaVV10"), (hole, "nonlocal_part", "hole: rest of the driver"), (hole.filter, "forward", "density filter"), (hole.filter, "adjoint", "density filter"),
                             (a, "forward", "hole: averages"), (a, "transpose", "hole: averages back"), (d, "sources", "hole: sources"), (d, "sources_back", "hole: sources"),
                             (d, "share", "hole: share"), (d, "energy", "hole: ions and pair")):
        timed(obj, name, label)
    best = None
    for _ in range(4):
        clock.clear()
        t = s.now()
        s.xc(spins)
        t = s.now() - t
        if best is None or t < best[0]:
            best = t, dict(clock)
    t, parts = best
    print(f"{case.name}: grid {s.cell.shape}, points {d.info}, one xc evaluation {t:.3f} s")
    parts["model at the points and the rest"] = t - sum(parts.values())
    for k, v in sorted(parts.items(), key=lambda x: -x[1]):
        print(f"   {k:36s} {v:.3f} s")


if __name__ == "__main__":
    for line in sys.argv[1:]:
        main(line)
