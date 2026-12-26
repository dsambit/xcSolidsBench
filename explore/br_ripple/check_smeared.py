"""Checks of smeared.py: potential against finite differences (hexagonal cell, odd and even meshes, both spins); hydrogen atom
against the note's values L/lap = 84 % at 3 bohr, 53 % at 5 bohr; a weak ripple of the uniform gas against (1 - e^-q)/q."""
import sys
import numpy as np
from smeared import FORMS, SmearedLaplacian, evaluate, operator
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
L = SmearedLaplacian(lat, g.shape, 0.1, C).forward(n * (1 + dn))
kap = 0.5 * k * k * 0.01 * (0.02 + 1e-8) ** (-2 / 3)
print("gas ripple: L/lap", np.dot(L[0], dn) / np.dot(-k * k * 0.01 * dn, dn), "expected", (1 - np.exp(-kap)) / kap)
L = operator("BR-gauss", lat, g.shape, C).forward(n * (1 + dn))
op = operator("BR-gauss", lat, g.shape, C)
q, dq = (float(v) for v in op._width(np.array(0.01)))
x = k * k / (4 * 3.0 * q)
print("gas ripple, gauss: L/lap", np.dot(L[0], dn) / np.dot(-k * k * 0.01 * dn, dn), "expected", np.exp(-x) * (1 + x * 0.01 * dq / (2 * q)))
op._set(np.logspace(-9, 2, 50))
print("nodes", op._nodes(range(12)).round(3), "sum of weights - 1:", np.abs(op.P.sum(0) - 1).max(), "smallest weight", op.P.min())
if len(sys.argv) > 1:
    N = 90; a = 14.0; ax = (np.arange(N) - N // 2) * a / N + 0.5 * a / N * 0
    X = np.meshgrid(ax, ax, ax, indexing="ij"); R = np.sqrt(sum(x ** 2 for x in X))
    n = np.exp(-2 * R) / np.pi
    L = SmearedLaplacian(a * np.eye(3), (N,) * 3, 0.1, C).forward(np.stack([n.ravel(), 0 * n.ravel()]))[0].reshape(n.shape)
    line = N // 2
    for i in range(line, N - 8, 6):
        print(f"H atom r {R[i, line, line]:.3f}  L/n {L[i, line, line] / n[i, line, line]:.4f}  lap/n {4 - 4 / max(R[i, line, line], 1e-9):.4f}")
