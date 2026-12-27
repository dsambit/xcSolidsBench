"""E_xc and its derivatives in the orbital sums of each spin. A functional gets, per spin density (one entry: both spins equal),

    rho, grad (the point gradient), p = 2 sum_i f_i Re psi_i* G psi_i, t = (1/2) sum_i f_i |G psi_i|^2, dp/da, dt/da        (G: its `kernel`)

and returns E_xc (Ha) and per spin (v_rho, v_p, v_t), the derivatives per volume; those through the width and through grad rho are in v_rho."""
from __future__ import annotations

import numpy as np

from .kernels import DensityFilter, PointGradient, SmearedGradient, _host


class PointModel:
    """A libxc functional of rho, grad rho, tau: G is the gradient, so p = grad rho and t = tau."""
    kernel, filtered = PointGradient, False

    def __init__(self, name, cell):
        from ..functional.libxc import LibxcFunctional
        self.name, self.cell, self.f = name, cell, LibxcFunctional(name)

    def width(self, rho, grad):
        return self.cell.xp.ones_like(rho)

    def __call__(self, spins):
        from ..functional.contract import PointInputs
        xp, s = self.cell.xp, [spins[0], spins[-1]]
        n = s[0]["rho"].size
        o = self.f.evaluate(PointInputs(np.stack([_host(x["rho"]) for x in s]), np.stack([_host(x["p"]) for x in s]),
                                        np.stack([_host(x["t"]) for x in s]), np.zeros((2, n)), np.zeros((2, 6, n))))
        return self.cell.w * o.e_sum, [tuple(xp.asarray(x[i]) for x in (o.d_rho, o.d_grad, o.d_tau)) for i in range(len(spins))]


class HoleModel:
    """The SCH-SI model of xchole (parameter sets 'SCH-SI', 'SCH-SI-PB') on its compiled route."""
    kernel, filtered = SmearedGradient, True

    def __init__(self, name, cell):
        from xchole.sch_si import grid_numerics
        from xchole.trainval.functional import get_adapter
        ad = get_adapter(name)
        self.name, self.cell, self.model, self.filter = name, cell, ad.scf_model(ad.point(name)), DensityFilter(cell)
        self.gpu = cell.xp is not np
        if self.gpu != (grid_numerics.process_backend() == "gpu"):
            raise RuntimeError("the model's JAX backend and the solver's array module are on different devices")

    def width(self, rho, grad):
        from xchole.core.gaussian_filter import width
        return width(rho, grad, self.cell.xp)

    def _jax(self, x):
        if not self.gpu:
            return x
        import jax.numpy as jnp
        return jnp.from_dlpack(self.cell.xp.ascontiguousarray(x))

    def __call__(self, spins):
        from xchole.core import smeared_gradient as SG
        from xchole.core.gaussian_filter import laplacian, width_grad
        from xchole.sch_si.grid_numerics import InputState, interleave
        xp, cell = self.cell.xp, self.cell
        fs = [self.filter.forward(s["rho"], s["grad"]) for s in spins]
        a, b = spins[0], spins[-1]
        Hn, total = self.filter.forward(a["rho"] + b["rho"], a["grad"] + b["grad"], first=True)
        args = interleave([(s["rho"],) + SG.inputs(s["rho"], s["p"], s["t"], xp) + (laplacian(H), H) for s, (H, _) in zip(spins, fs)], Hn)
        e, g = self.model.e_grad(*[self._jax(x) for x in (xp.full(cell.n, cell.w),) + args])
        g = [(xp.from_dlpack(x) if self.gpu else np.asarray(x)) / cell.w for x in g]
        nr, ng = self.filter.adjoint(total, g[10])
        out = []
        for i, (s, (_, st)) in enumerate(zip(spins, fs)):
            vr, vg, vt, vl, vh = (g[k + i] for k in (0, 2, 4, 6, 8))
            hr, hg = self.filter.adjoint(st, InputState._dH(vl, vh))
            wr, wp, wt = SG.adjoint(s["rho"], s["p"], vg, vt, xp)
            _, ar, ag = width_grad(s["rho"], s["grad"], xp)
            va = (wp * s["dp"]).sum(0) + wt * s["dt"]
            out.append((vr + wr + hr + nr + va * ar - cell.div(hg + ng + va * ag), wp, wt))
        return float(e), out


def functional(name, cell):
    from ..functional.libxc import LIBXC_CODES
    return (PointModel if name in LIBXC_CODES else HoleModel)(name, cell)
