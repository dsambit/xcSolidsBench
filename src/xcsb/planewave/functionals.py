"""The functionals of the solver. A functional is one object; the solver knows neither its name nor its inputs:

    kernel(qmax, xp)      its orbital gradient G (kernels.py: rank, u(a), v(q2), dtype, compress; optional: fitted)
    width(rho)            the width a(r) of G from a spin density, up to kernels.A_MAX (ones for the point gradient)
    f(spins)              -> E_xc (Ha), [(v_rho, v_p, v_t)] per spin, the derivatives per volume

with, per spin density (one entry: both spins equal), spins = [dict(rho, p, t, dp, dt, a)]:

    p = 2 sum_i f_i Re psi_i* G psi_i,   t = (1/2) sum_i f_i |G psi_i|^2,   dp = dp/da, dt = dt/da.

v_rho contains the derivative through the width. All processes of cell.comm call f at the same time with the same input, and each gets the whole result;
over_points and the terms of kernels.py and pairs.py share the work. Optional, for terms added to a functional: ingredients(spin) -> (g, tau, back), its own
gradient and kinetic energy density and the transpose back(v_g, v_tau) -> (v_rho, v_p, v_t).

A functional is made by a factory(cell). Names: the libxc functionals below, and whatever a package registers when it is imported,

    register(functionals={name: factory}, terms={name: make(functional, *numbers)}),

where a term makes a new functional of a finished one: "NAME+TERM(8.5)". DESIGN.md, Sec. 4b, says how to add one."""
from __future__ import annotations

import functools
import re

import numpy as np

from ..functional.contract import PointInputs
from ..functional.libxc import LIBXC_CODES, LibxcFunctional
from .device import host
from .kernels import PointGradient

FUNCTIONALS, TERMS = {}, {}


def register(functionals={}, terms={}):
    """Names for functional(). A name stands for one functional: taking one that is in use by another raises."""
    for old, new in ((FUNCTIONALS, functionals), (TERMS, terms)):
        for name, make in new.items():
            if old.setdefault(name, make) is not make:
                raise ValueError(f"the name {name!r} is registered already")


def functional(f, cell):
    """The functional of a cell: f is a registered name, NAME+TERM(numbers), a factory f(cell), or a finished object."""
    if isinstance(f, str):
        m = re.fullmatch(r"(.+)\+(\w+)\(([-0-9.e,]*)\)", f)
        table, name = (TERMS, m[2]) if m else (FUNCTIONALS, f)
        if name not in table:
            raise KeyError(f"no {'term' if m else 'functional'} {name!r}; known: {', '.join(sorted(table))}")
        return table[name](functional(m[1], cell), *(float(x) for x in m[3].split(",") if x)) if m else table[name](cell)
    return f if hasattr(f, "cell") else f(cell)


def over_points(cell, f, *fields):
    """The energies and derivatives of a pointwise function whose points are shared: f(*own parts of the fields) -> (numbers, [arrays (..., own points)]),
    summed and put together over the processes. fields: arrays with the grid on the last axis."""
    xp, comm = cell.xp, cell.comm
    own = comm.part(cell.n)
    e, parts = f(*(x[..., own] for x in fields))
    if comm.size == 1:
        return np.array(e, float), parts
    rows = [x.reshape(-1, x.shape[-1]) for x in parts]
    y = xp.zeros((sum(map(len, rows)), cell.n))
    y[:, own] = xp.concatenate(rows)
    y, out, i = comm.total(y), [], 0
    for x, r in zip(parts, rows):
        out.append(y[i:i + len(r)].reshape(x.shape[:-1] + (cell.n,)))
        i += len(r)
    return comm.total(np.array(e, float)), out


class PointModel:
    """A libxc functional of rho, grad rho, tau: G is the gradient, so p = grad rho and t = tau."""
    kernel = PointGradient

    def __init__(self, name, cell):
        self.cell, self.f = cell, LibxcFunctional(name)

    def width(self, rho):
        return self.cell.xp.ones_like(rho)

    def ingredients(self, s):
        return s["p"], s["t"], lambda vg, vt: (0 * s["rho"], vg, vt)

    def _points(self, *x):
        """(energy density sum, derivatives) of rho, p, t of both spins, on the host."""
        xp, (rho, p, t) = self.cell.xp, (np.stack([host(y) for y in x[i::3]]) for i in range(3))
        n = rho.shape[1]
        o = self.f.evaluate(PointInputs(rho, p, t, np.zeros((2, n)), np.zeros((2, 6, n))))
        return [o.e_sum], [xp.asarray(y[i]) for i in range(2) for y in (o.d_rho, o.d_grad, o.d_tau)]

    def __call__(self, spins):
        e, v = over_points(self.cell, self._points, *(s[k] for s in (spins[0], spins[-1]) for k in ("rho", "p", "t")))
        return self.cell.w * float(e[0]), [tuple(v[3 * i:3 * i + 3]) for i in range(len(spins))]


register({name: functools.partial(PointModel, name) for name in LIBXC_CODES})
