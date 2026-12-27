"""How much rounding and the random start change the number of SCF steps, on one device: the same case with several random starts of the orbitals.

    python explore/planewave_parallel/seeds.py [--gpu] "Al111x5 SCH-SI 100" SEED [SEED ...]"""
import sys

from xcsb.bench import cases
from xcsb.bench.run import build
from xcsb.planewave import device
from xcsb.planewave.solver import scf

xp = device.array_module("--gpu" in sys.argv)
line, *seeds = (a for a in sys.argv[1:] if a != "--gpu")
case, = cases.parse(line)
for seed in map(int, seeds):
    s = build(case, xp)
    s.k = [o.start(s, o.spin, seed) for o in s.k]
    r = scf(s, tol=case.tol, maxiter=case.maxiter, log=lambda *_: None)
    print(f"{case.name} seed {seed}: {r['status']} {r['iterations']} steps  E {2 * r['energies']['total']:.9f} Ry", flush=True)
    device.release(xp)
