"""Checks of smeared.py: potential against finite differences (hexagonal cell, odd and even meshes, both spins); a smooth
atom-like density against the exact integral (argument: points per edge); a weak ripple of the uniform gas against (1 - e^-q)/q."""
import sys
import numpy as np
from smeared import FORMS, GaussLaplacian, evaluate, operator
from xcsb.grid.spectral import SpectralGrid
from xcsb.parallel.mpi import SerialComm

C = SerialComm()
if not hasattr(C, "alltoall"):
    SerialComm.alltoall = lambda self, x: x
rng = np.random.default_rng(0)
lat = np.array([[4.0, 0, 0], [-2.0, 2 * np.sqrt(3), 0], [0, 0, 9.0]])
g = SpectralGrid(lat, (15, 16, 36), 80.0)
xyz = g.points()


def smooth(scale):
    c = np.zeros(g.shape, complex)
    f = g.ifft_real(g.mask * (g.G2 < 12) * g.fft(rng.normal(size=g.shape)))
    return scale * f / np.abs(f).max()


z = xyz[2]
base = 0.002 + 0.2 * np.exp(-((z - 4.5) / 1.6) ** 2)
rho = np.stack([g.project(base * (1 + smooth(0.3))), g.project(0.6 * base * (1 + smooth(0.3)))])
gr = g.derivatives(rho)[0]
tau = g.project((gr ** 2).sum(1) / (8 * rho) + 2.0 * rho ** (5 / 3))
for form in FORMS:
  r = evaluate(g, rho, tau, C, form)
  for name, s in (("up", 0), ("down", 1)):
    d = g.project(base * smooth(1.0))
    dr = np.zeros_like(rho); dr[s] = d
    for h in (1e-3, 1e-4):
        num = (evaluate(g, rho + h * dr, tau, C, form).e_xc - evaluate(g, rho - h * dr, tau, C, form).e_xc) / (2 * h)
        print(f"{form} potential, {name}: FD {num:.10f}  analytic {g.weight * np.sum(r.v[s] * d):.10f}  (h {h:g})")
n, q = np.full((2, g.npts), 0.01), 3
k = 2 * np.pi * q / 9.0
dn = 1e-5 * np.cos(k * z).ravel()
g2 = np.stack([(1e-5 * 0.01 * k * np.sin(k * z).ravel()) ** 2] * 2)
kap = 0.5 * k * k * 0.01 * (0.02 + 1e-8) ** (-2 / 3)
a, da, _ = (float(v) for v in GaussLaplacian.width(np.array(0.01), 0.0))
y = k * k / (4 * FORMS["BR-gauss"][1] * a)
for form, want in (("BR-avg", (1 - np.exp(-kap)) / kap), ("BR-gauss", np.exp(-y) * (1 + y * 0.01 * da / (2 * a)))):
    L = operator(form, lat, g.shape, C).forward(n * (1 + dn), g2)
    print(f"{form}: gas ripple L/lap {np.dot(L[0], dn) / np.dot(-k * k * 0.01 * dn, dn):.6f} expected {want:.6f}")
two, g2 = rho.reshape(2, -1), (gr ** 2).sum(1).reshape(2, -1)
for form in FORMS:                                                # spin s answers to its own density only
    f = operator(form, lat, g.shape, C).forward
    d = np.abs(f(two, g2)[0] - f(np.stack([two[0], 3 * two[1]]), np.stack([g2[0], 9 * g2[1]]))[0]).max()
    print(f"{form}: change of L_up when rho_down is replaced: {d:.1e}")
if len(sys.argv) > 1:
    N, a = int(sys.argv[1]), 14.0
    ax = (np.arange(N) - N // 2) * a / N
    X = np.meshgrid(ax, ax, ax, indexing="ij"); R = np.sqrt(sum(x ** 2 for x in X))
    import analytic as an                                         # a smooth density with an exponential tail, against the exact integral
    n = np.exp(-2 * np.sqrt(R ** 2 + 1)) / np.pi
    r, w = an.radial_grid()
    d = np.exp(-2 * np.sqrt(r ** 2 + 1)) / np.pi
    line = [(i, N // 2, N // 2) for i in range(N // 2, N - 10, 6)]
    for form in FORMS:
        L = operator(form, a * np.eye(3), (N,) * 3, C).forward(np.stack([n.ravel()] * 2), np.stack([(4 * R ** 2 / (R ** 2 + 1) * n ** 2).ravel()] * 2))[0].reshape(n.shape)
        x = np.interp([R[i] for i in line], r, an.smear(FORMS[form][0], r, w, d, -2 * r / np.sqrt(r ** 2 + 1) * d) / d)
        print(f"{form}, L/n at r, grid (exact): " + "  ".join(f"{R[i]:.2f}: {L[i] / n[i]:.3f} ({y:.3f})" for i, y in zip(line, x)))
