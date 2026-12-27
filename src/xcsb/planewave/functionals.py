"""The functionals of the solver. A functional is one object; nothing outside this file knows a functional's name or its inputs:

    kernel(qmax, xp)      its orbital gradient G (kernels.py: rank, u(a), v(q2), dtype, compress; optional: fitted)
    width(rho)            the width a(r) of G from a spin density (ones for the point gradient)
    f(spins)              -> E_xc (Ha), [(v_rho, v_p, v_t)] per spin, the derivatives per volume

with, per spin density (one entry: both spins equal), spins = [dict(rho, p, t, dp, dt, a)]:

    p = 2 sum_i f_i Re psi_i* G psi_i,   t = (1/2) sum_i f_i |G psi_i|^2,   dp = dp/da, dt = dt/da.

v_rho contains the derivative through the width. Optional: ingredients(spin) -> (g, tau, back), the functional's own gradient and kinetic energy density
and the transpose back(v_g, v_tau) -> (v_rho, v_p, v_t), which a term added to it uses (metavv10.py). A functional is made by factory(cell): a class with cell as its only argument, or an
entry of FUNCTIONALS. DESIGN.md, Sec. 4b, says how to add one."""
from __future__ import annotations

import functools
import re

import numpy as np

from .device import from_jax, host, to_jax
from .kernels import DensityFilter, PointGradient, SmearedGradient


class PointModel:
    """A libxc functional of rho, grad rho, tau: G is the gradient, so p = grad rho and t = tau."""
    kernel = PointGradient

    def __init__(self, name, cell):
        from ..functional.libxc import LibxcFunctional
        self.cell, self.f = cell, LibxcFunctional(name)

    def width(self, rho):
        return self.cell.xp.ones_like(rho)

    def ingredients(self, s):
        return s["p"], s["t"], lambda vg, vt: (0 * s["rho"], vg, vt)

    def __call__(self, spins):
        from ..functional.contract import PointInputs
        xp, s = self.cell.xp, [spins[0], spins[-1]]
        n = s[0]["rho"].size
        o = self.f.evaluate(PointInputs(np.stack([host(x["rho"]) for x in s]), np.stack([host(x["p"]) for x in s]),
                                        np.stack([host(x["t"]) for x in s]), np.zeros((2, n)), np.zeros((2, 6, n))))
        return self.cell.w * o.e_sum, [tuple(xp.asarray(x[i]) for x in (o.d_rho, o.d_grad, o.d_tau)) for i in range(len(spins))]


class SmearedFunctional:
    """The common part of functionals of the smeared ingredients of xchole: per spin rho, the model's gradient g and kinetic energy density tau (made of the
    smeared p, t), the filtered Laplacian and Hessian (lap, H), and the total density's filtered Hessian and gradient Hn. A model supplies

        energy(spins, Hn) -> E_xc (Ha), [(v_rho, v_g, v_tau, v_lap, v_H)] per spin, v_Hn    (derivatives per volume, arrays of the solver's module)

    for spins = [(rho, g, tau, lap, H)]; the chain rule back to (v_rho, v_p, v_t) is here."""
    kernel = SmearedGradient

    def __init__(self, cell):
        self.cell, self.filter = cell, DensityFilter(cell)

    def width(self, rho):
        from xchole.core.gaussian_filter import width
        return width(rho, self.cell.xp)

    def ingredients(self, s):
        from xchole.core import smeared_gradient as SG
        from xchole.core.gaussian_filter import width_grad
        xp = self.cell.xp

        def back(vg, vt):
            wr, wp, wt = SG.adjoint(s["rho"], s["p"], vg, vt, xp)
            return wr + ((wp * s["dp"]).sum(0) + wt * s["dt"]) * width_grad(s["rho"], xp)[1], wp, wt
        return SG.inputs(s["rho"], s["p"], s["t"], xp) + (back,)

    def __call__(self, spins):
        from xchole.core.gaussian_filter import laplacian
        from xchole.sch_si.grid_numerics import InputState
        xp = self.cell.xp
        fs = [self.filter.forward(s["rho"]) for s in spins]
        a, b = spins[0], spins[-1]
        Hn, total = self.filter.forward(a["rho"] + b["rho"], first=True)
        own = [self.ingredients(s) for s in spins]
        e, vs, vn = self.energy([(s["rho"], g, tau, laplacian(H), H) for s, (g, tau, _), (H, _) in zip(spins, own, fs)], Hn)
        nr, out = self.filter.adjoint(total, vn), []
        for (_, _, back), (_, st), (vr, vg, vt, vl, vh) in zip(own, fs, vs):
            wr, wp, wt = back(vg, vt)
            out.append((vr + wr + self.filter.adjoint(st, InputState._dH(vl, vh)) + nr, wp, wt))
        return e, out


class HoleModel(SmearedFunctional):
    """The SCH-SI model of xchole on its compiled route; name: the parameter set."""

    def __init__(self, name, cell):
        from xchole.sch_si import grid_numerics
        from xchole.trainval.functional import get_adapter
        super().__init__(cell)
        ad = get_adapter(name)
        self.model = ad.scf_model(ad.point(name))
        if (cell.xp is not np) != (grid_numerics.process_backend() == "gpu"):
            raise RuntimeError("the model's JAX backend and the solver's array module are on different devices")

    def energy(self, spins, Hn):
        from xchole.sch_si.grid_numerics import interleave
        xp, cell = self.cell.xp, self.cell
        e, g = self.model.e_grad(*[to_jax(xp, x) for x in (xp.full(cell.n, cell.w),) + interleave(spins, Hn)])
        g = [from_jax(xp, x) / cell.w for x in g]
        return float(e), [tuple(g[k + i] for k in (0, 2, 4, 6, 8)) for i in range(len(spins))], g[10]


FUNCTIONALS = {**{n: functools.partial(PointModel, n) for n in ("PBE", "r2SCAN", "TPSS")},
               **{n: functools.partial(HoleModel, n) for n in ("SCH-SI", "SCH-SI-PB")}}


def functional(f, cell):
    """The functional of a cell: f is a name of FUNCTIONALS, NAME+metaVV10(b), a factory f(cell), or a finished object."""
    if isinstance(f, str):
        m = re.fullmatch(r"(.+)\+metaVV10\(([0-9.]+)\)", f)
        if m:
            from .metavv10 import WithMetaVV10
            return WithMetaVV10(functional(m[1], cell), float(m[2]))
        if f not in FUNCTIONALS:
            raise KeyError(f"no functional {f!r}; known: {', '.join(sorted(FUNCTIONALS))}")
        f = FUNCTIONALS[f]
    return f if hasattr(f, "cell") else f(cell)
