"""Where a step of xcsb.planewave spends its time: seconds of its parts with the device's work finished after each, on the starting orbitals of one system.

    python explore/planewave_profile/run.py --system Al111x5 --ecut 100 [--kmesh 10 10 1] [--gpu]

First the primitives for one batch (first call apart: it contains the FFT plan), then the parts of one SCF step."""
import argparse

import numpy as np

from xcsb.bench.cases import Case
from xcsb.bench.run import build
from xcsb.planewave import device

ap = argparse.ArgumentParser()
ap.add_argument("--system", default="Al111x5"); ap.add_argument("--ecut", type=float, default=100.0); ap.add_argument("--kmesh", type=int, nargs=3)
ap.add_argument("--gpu", action="store_true"); ap.add_argument("--functional", default="SCH-SI")
a = ap.parse_args()
xp = device.array_module(a.gpu)
s = build(Case(a.system, a.functional, a.ecut, k=a.kmesh), xp)
cell = s.cell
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


b, K = s._batches(nb)[0].stop, len(s.planes)
c, n = o.c[:b], M * b
f = xp.ones((n,) + N, complex)
clock("3D FFT of the whole box, in place", lambda: device.fft(xp, "ifftn", f, N), n)
del f
u, du = [x.astype(np.dtype(s.G.dtype).type(0).real.dtype) for x in s.G.u(xp.full(cell.n, 1.0))]
E = s.E.astype(s.G.dtype)
KL = K * N[1] * N[2]
F = clock("scatter", lambda: device.scatter(xp, c, o.v, o.plane_index, KL, s.G.dtype), n).reshape(M, b, K, N[1], N[2])
F = clock("2D FFT of the filled planes", lambda: device.fft(xp, "ifftn", F, N[1:]), n).reshape(M, b, K, -1)
g, = clock("synthesis, one set", lambda: device.synthesis(xp, F, [u], E, s.planes), n)
g, g1 = clock("synthesis, two sets", lambda: device.synthesis(xp, F, [u, du], E, s.planes), n)
F = clock("analysis", lambda: device.analysis(xp, g, u, E, s.planes), n).reshape(M, b, -1)
clock("gather", lambda: device.gather(xp, F, o.v, o.plane_index, complex), n)
del F
psi, w, z = s._to_r(o, c), xp.ones(b), [xp.zeros(cell.n) for _ in range(4)]
clock("density sums, one direction", lambda: device.density_sums(xp, psi, g, g1, w, *z), b)
clock("flux, one direction", lambda: device.flux(xp, psi, g, z[0], z[1], g1), b)
del g, g1, psi
f = np.ones((len(s.k), 1, nb)) * cell.kweights[:, None, None] * s.nel / 2 / nb
_, sp, new = s.evaluate(f)
pot = dict(new[0], u=s.G.u(new[0]["a"])[0])
clock("W on all bands of one k-point", lambda: s.multiply(o, o.c, pot=pot), nb)
clock("H without W on them", lambda: s.apply(o, o.c, dict(V=pot["V"], vp=None)), nb)
clock("Davidson, 6 expansions, one k-point", lambda: s.solve(o, pot, 1e-12, 6, nb), 1, 2)
clock("fields (all k-points)", lambda: s.fields(f), len(s.k) * nb, 2)
clock("exchange-correlation call", lambda: s.xc(sp), 1, 3)
if hasattr(s.xc, "filter"):                                                     # its parts, one spin density
    from xchole.core.gaussian_filter import laplacian                          # the parts of xchole.planewave's SmearedFunctional
    x, F = sp[0], s.xc.filter
    clock("  density filter", lambda: F.forward(x["rho"]))
    clock("  density filter with the gradient", lambda: F.forward(2 * x["rho"], first=True))
    H, state = F.forward(x["rho"])
    Hn, total = F.forward(2 * x["rho"], first=True)
    ingr = s.xc.ingredients(x)
    _, vs, vn = clock("  the model at the grid points", lambda: s.xc.energy([(x["rho"], ingr[0], ingr[1], laplacian(H), H)], Hn))
    clock("  transposed filter", lambda: F.adjoint(state, vs[0][4]))
    clock("  transposed filter with the gradient", lambda: F.adjoint(total, vn))
if hasattr(s.xc, "pairs"):
    clock("  nonlocal part", lambda: s.xc.nonlocal_part(sp))
from xcsb.planewave.solver import Anderson                                       # noqa: E402
mix = Anderson(s, 0.8, 8)
y, w = mix.pack(new), mix.weight(sp)
number = iter(range(100))
for _ in range(8):                                                               # fills the history
    i = next(number)
    mix.step(y * (1 + 1e-3 * i), y * np.cos(i), w, 2 * sp[0]["rho"])
clock("mixing", lambda: mix.step(y * (1 + 1e-3 * next(number)), y * np.cos(next(number)), w, 2 * sp[0]["rho"]))
clock("symmetry average of p", lambda: cell.symmetrize(sp[0]["p"], True))
clock("Hartree potential", lambda: s.hartree(sp[0]["rho"]))
print("memory (GB)", device.memory_gb(xp))
