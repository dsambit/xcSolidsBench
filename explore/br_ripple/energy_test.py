"""Is a converged state a minimum? Energy change when every orbital is multiplied by the same weak ripple
g = N [1 + eps cos(k z)] along a3 (k = 2 pi m / c), evaluated from the converged (rho, tau) with the exact field changes

    rho' = g^2 rho,    tau' = g^2 tau + g (dg/dz) (d rho/dz) / 2 + rho (dg/dz)^2 / 2 .

    python energy_test.py RUN_DIR FUNCTIONAL [EPS_K2 ...]        eps = EPS_K2 / k^2 (the change of lap rho / rho is 2 EPS_K2)

dE = mean over the signs of eps (the first order cancels) of the kinetic + E_xc + Hartree change, mHa per cell. Left out: the
second-order change of the pseudopotential energy, of order eps^2 without the factor k^2 of the kinetic term. The largest k
that the orbital cutoff can represent on top of an orbital of zero wavevector is sqrt(ecutwfc); rows above it are not printed.
"""
import sys

import numpy as np

from xcsb.functional import get
from xcsb.functional.contract import PointInputs
from xcsb.grid.spectral import SpectralGrid
from xcsb.host.evaluate import point_inputs


def main():
    d = np.load(sys.argv[1] + "/fields.npz")
    f = get(sys.argv[2])
    amps = [float(x) for x in sys.argv[3:]] or [0.01, 0.3, 1.0, 3.0]
    rho, tau = np.maximum(d["rho"], 0.0), np.maximum(d["tau"], 0.0)
    g = SpectralGrid(d["lattice"], rho.shape[1:], float(d["ecutrho"]))
    x, grad = point_inputs(g, rho, tau, True, False)
    n3, c = g.shape[2], g.lattice[2, 2]
    z = np.arange(n3) * c / n3
    w = g.weight
    e0 = w * f.evaluate(x).e_sum
    lap = x.lapl.reshape(rho.shape)
    G2 = np.where(g.G2 > 0, g.G2, 1.0)

    def hartree(dr):
        c_ = np.fft.fftn(dr) / g.npts
        return 2 * np.pi * g.volume * float(np.sum(np.where(g.G2 > 0, np.abs(c_) ** 2 / G2, 0.0)))

    print(f"{sys.argv[1].split('/')[-1]}  E_xc {e0:.6f} Ha, electrons {w * rho.sum():.4f}; dE in mHa per cell")
    print(f"{'k':>6s} {'k^2 Ry':>7s} " + " ".join(f"{'eps k^2=' + format(a, 'g'):>14s}" for a in amps))
    kmax = np.sqrt(float(d["ecutrho"]) / 4)
    for m in np.unique(np.round(np.linspace(0.15, 1.0, 9) * kmax * c / (2 * np.pi)).astype(int)):
        k = 2 * np.pi * m / c
        row = []
        for a in amps:
            tot = 0.0
            for s in (1, -1):
                eps = s * a / k ** 2
                h, h1, h2 = 1 + eps * np.cos(k * z), -eps * k * np.sin(k * z), -eps * k * k * np.cos(k * z)
                nrm = (rho.sum() / (h ** 2 * rho).sum())
                r = nrm * h ** 2 * rho
                gz = grad[:, 2]
                t = nrm * (h ** 2 * tau + 0.5 * h * h1 * gz + 0.5 * rho * h1 ** 2)
                g1 = nrm * h ** 2 * grad
                g1[:, 2] += nrm * 2 * h * h1 * rho
                L = nrm * (h ** 2 * lap + 4 * h * h1 * gz + 2 * rho * (h1 ** 2 + h * h2))
                n = g.npts
                e = f.evaluate(PointInputs(np.ascontiguousarray(r.reshape(2, n)), np.ascontiguousarray(g1.reshape(2, 3, n)),
                                           np.ascontiguousarray(t.reshape(2, n)), np.ascontiguousarray(L.reshape(2, n)), x.hess)).e_sum * w
                tot += 0.5 * ((t - tau).sum() * w + e - e0 + hartree((r - rho).sum(0)))
            row.append(1e3 * tot)
        print(f"{k:6.2f} {k * k:7.1f} " + " ".join(f"{v:14.6f}" for v in row), flush=True)


if __name__ == "__main__":
    main()
