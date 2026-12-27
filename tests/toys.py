"""Two functionals made for the tests, defined outside the package, and with them an example of each kind: one of the smeared gradients and the filtered
second derivatives, one of the point gradient."""
import numpy as np

from xcsb.planewave.kernels import DensityFilter, PointGradient, SmearedGradient


class SmearedToy:
    """Every smeared ingredient, with a width of its own: a = 0.75 (6 pi^2 rho)^(2/3)."""
    kernel = SmearedGradient

    def __init__(self, cell):
        self.cell, self.filter = cell, DensityFilter(cell, self.width_and_slope)

    def width_and_slope(self, rho):
        n = rho + 1e-30
        a = 0.75 * (6 * np.pi ** 2 * n) ** (2 / 3)
        return a, 2 / 3 * a / n

    def width(self, rho):
        return self.width_and_slope(rho)[0]

    def __call__(self, spins):
        e, out, F, w = 0.0, [], self.filter, self.cell.w
        Hn, total = F.forward(spins[0]["rho"] + spins[-1]["rho"], first=True)                    # the filtered Hessian and gradient of the total density
        vn = F.adjoint(total, 2e-3 * Hn)
        for s in spins:
            r, p, t = s["rho"], s["p"], s["t"]
            H, state = F.forward(r)
            lap, vh = H[0] + H[3] + H[5], 0.002 * H
            e += w * 2 / len(spins) * float((-0.9 * r ** (4 / 3) + 0.05 * t - 0.01 * (p * p).sum(0) + 0.002 * lap * r + 0.001 * (H * H).sum(0)).sum())
            for c in (0, 3, 5):
                vh[c] += 0.002 * r
            vp, vt = -0.02 * p, 0.05 + 0 * t
            width = ((vp * s["dp"]).sum(0) + vt * s["dt"]) * self.width_and_slope(r)[1]
            out.append((-1.2 * r ** (1 / 3) + 0.002 * lap + F.adjoint(state, vh) + vn + width, vp, vt))
        return e + 1e-3 * w * float((Hn ** 2).sum()), out


class PointToy:
    """A kinetic, a gradient and a local term of the point gradient."""
    kernel = PointGradient

    def __init__(self, cell):
        self.cell = cell

    def width(self, rho):
        return self.cell.xp.ones_like(rho)

    def __call__(self, spins):
        w, x = self.cell.w * 2 / len(spins), [(s["rho"], s["p"], s["t"]) for s in spins]
        e = sum(w * (-0.9 * r ** (4 / 3) + 0.05 * t + 0.01 * (p * p).sum(0)).sum() for r, p, t in x)
        return float(e), [(-1.2 * r ** (1 / 3), 0.02 * p, 0.05 + 0 * t) for r, p, t in x]
