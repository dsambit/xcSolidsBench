"""The precision of the Davidson expansion block (solver.System, expansion): the same runs with complex128 and complex64.

    python explore/planewave_parallel/precision.py [--gpu] "Al111x5 SCH-SI 100" "Al111x5 r2SCAN 100" ...

A first run of each case fills the kernel caches; then energy, steps, residual of the bands with the full H in double precision, and seconds."""
import dataclasses
import sys

import numpy as np

from xcsb.bench import cases
from xcsb.bench.run import build
from xcsb.planewave import device
from xcsb.planewave.solver import scf

xp = device.array_module("--gpu" in sys.argv)
for line in (a for a in sys.argv[1:] if a != "--gpu"):
    case, = cases.parse(line)
    for dtype in (np.complex128, np.complex64):
        for warm in (True, False):
            s = build(dataclasses.replace(case, maxiter=2) if warm else case, xp)
            s.expansion = dtype
            r = scf(s, tol=case.tol, maxiter=2 if warm else case.maxiter, log=lambda *_: None)
            h = r["history"][1:]
            device.release(xp)
        print(f"{case.name:28s} {dtype.__name__:10s} {r['status']} {r['iterations']} steps  E {2 * r['energies']['total']:.9f} Ry  full residual {r['full_residual']:.2e}"
              f"  largest band residual at the end {h[-1]['band_residual']:.2e}  H per step {np.mean([x['applied'] for x in h]):.0f}"
              f"  eigen {np.mean([x['seconds_eigen'] for x in h]):.3f} s per step, step {np.mean([x['seconds'] for x in h]):.3f} s", flush=True)
