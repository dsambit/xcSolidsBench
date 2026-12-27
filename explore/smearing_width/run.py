"""python -m xcsb run with further functionals: SCH-SI with the orbital gradients smeared more narrowly, the exponent b multiplied by a factor
(SCH-SI-b1.5, SCH-SI-b2, SCH-SI-b3; the filtered second derivatives, the parameters and the norms stay SCH-SI's). Same arguments."""
import functools
import sys

import xchole.planewave  # noqa: F401
from nonlocalxcpw.functionals import register
from xchole.core import smeared_gradient as SG
from xchole.core.gaussian_filter import C_WIDTH, width, width_grad
from xchole.planewave import HoleModel

from xcsb.__main__ import main


class Narrow(HoleModel):
    def __init__(self, factor, cell):
        super().__init__("SCH-SI", cell)
        self.factor, self.gas = factor, SG._gas(C_WIDTH * factor)
        self.K = (1.0 / self.gas[1] ** 2 - 1.0 / self.gas[0]) / 8.0

    def width(self, rho):
        return self.factor * width(rho, self.cell.xp)

    def ingredients(self, s):
        """SmearedFunctional.ingredients with the gas constants of this width."""
        xp, (chi, m), K = self.cell.xp, self.gas, self.K
        v = s["p"] / (s["rho"] + SG.RHO_MIN)

        def back(vg, vt):
            wr, wp, wt = -K * vt * (v * v).sum(0), vg / m + 2 * K * vt * v, vt / chi
            return wr + self.factor * ((wp * s["dp"]).sum(0) + wt * s["dt"]) * width_grad(s["rho"], xp)[1], wp, wt
        return s["p"] / m, s["t"] / chi + K * (s["p"] * v).sum(0), back


register({f"SCH-SI-b{f:g}": functools.partial(Narrow, f) for f in (1.0, 1.5, 2.0, 3.0)})
if __name__ == "__main__":
    sys.exit(main())
