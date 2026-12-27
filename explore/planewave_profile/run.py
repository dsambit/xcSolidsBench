"""Where a step of xcsb.planewave spends its time: seconds of its parts with the device's work finished after each, on the starting orbitals of one system.

    python explore/planewave_profile/run.py --system Al111x5 --ecut 100 [--kmesh 10 10 1] [--gpu]

First the primitives for one batch (first call apart: it contains the FFT plan), then the parts of one SCF step."""
import argparse
import os

import numpy as np

from xcsb.planewave import device
from xcsb.planewave.__main__ import SYSTEMS
from xcsb.planewave.crystal import Crystal, Pseudo
from xcsb.planewave.functionals import functional
from xcsb.planewave.solver import System
from xcsb.pseudo import check_element

ap = argparse.ArgumentParser()
ap.add_argument("--system", default="Al111x5"); ap.add_argument("--ecut", type=float, default=100.0); ap.add_argument("--kmesh", type=int, nargs=3)
ap.add_argument("--gpu", action="store_true")
a = ap.parse_args()
xp = device.array_module(a.gpu)
make, k = SYSTEMS[a.system]
x = make()
el = [x.elements[lab] for lab in x.labels]
cell = Crystal(x.lattice, x.frac, el, a.ecut / 2, a.kmesh or k, xp)
s = System(cell, {e: Pseudo(check_element(e, os.environ["XCSB_PSEUDO_DIR"])["path"]) for e in dict.fromkeys(el)}, lambda c: functional("SCH-SI", c))
o, M, nb, N = s.k[-1], s.G.rank, s.nbnd, cell.shape
print(f"{a.system} {a.ecut:g} Ry: grid {N}, {len(s.k)} k, {nb} bands, rank {M}, batches of {s._batches(nb)[0].stop} bands", flush=True)


def clock(name, f, per=1, repeat=4):
    t = []
    for _ in range(repeat):
        t0 = s.now()
        r = f()
        t.append(s.now() - t0)
    print(f"{name:46s} first {t[0]:9.4f} s   then {min(t[1:]):9.4f} s   per unit {1e3 * min(t[1:]) / per:8.4f} ms", flush=True)
    return r


b = s._batches(nb)[0].stop
c = o.c[0][:b]
for n in (b, M * b):
    f = xp.ones((n,) + N, complex)
    clock(f"FFT, batch {n}", lambda: device.fft(xp, "ifftn", f, N), n)
if a.gpu:                                                       # the plan kept, the transform in place
    from cupyx.scipy.fft import get_fft_plan, ifftn
    with get_fft_plan(f, axes=(1, 2, 3)):
        clock(f"FFT in place, batch {n}", lambda: ifftn(f, axes=(1, 2, 3), overwrite_x=True), n)
del f
cc = o.v[:, None] * c[None]
clock("zeros + scatter, M x bands", lambda: xp.zeros(cc.shape[:-1] + (cell.n,), complex).__setitem__((Ellipsis, o.index), cc), M * b)
F = clock("_to_r, M x bands", lambda: s._to_r(o, cc), M * b)
u, du = s.G.u(xp.full(cell.n, 1.0))


def total():
    y = u[0] * F[0]
    for m in range(1, M):
        y += u[m] * F[m]
    return y


clock("sum over m of u_m f_m", total, M * b)
clock("_to_q, M x bands", lambda: s._to_q(o, F), M * b)
del F
clock("smeared, one set", lambda: s.smeared(o, c, [u]), 3 * M * b)
clock("smeared, two sets", lambda: s.smeared(o, c, [u, du]), 3 * M * b)
f = np.ones((len(s.k), 1, nb)) * cell.kweights[:, None, None] * s.nel / 2 / nb
_, sp, new = s.evaluate(f)
pot = dict(new[0], u=s.G.u(new[0]["a"])[0])
clock("W on all bands of one k-point", lambda: s.smeared_operator(o, o.c[0], pot), nb)
clock("local part of H on them", lambda: s.local(o, o.c[0], pot["V"]), nb)
clock("Davidson, 6 expansions, one k-point", lambda: s.solve(o, 0, pot, 1e-12, 6, nb), 1, 2)
clock("fields (all k-points)", lambda: s.fields(f), len(s.k) * nb, 2)
clock("exchange-correlation call", lambda: s.xc(sp), 1, 3)
print("memory (GB)", device.memory_gb(xp))
