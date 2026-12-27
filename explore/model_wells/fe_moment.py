"""How the ferromagnetic moment of a crystal answers to the model's parameters, without a response calculation.

At fixed moment M the energy E(M, theta) is stationary in the orbitals: dE/dtheta = dE_xc/dtheta on the converged density. The moment M* has dE/dM = 0, so that
    dM*/dtheta = -(d/dM dE_xc/dtheta) / (d2E/dM2),
both from a few runs at fixed M. dE/dM = (mu_up - mu_down)/2 comes out of every run.

    python fe_moment.py POINT SYSTEM ECUT_RY k MOMENT[,MOMENT...] gpu(0|1) [NAME=VALUE ...]
POINT: a parameter set or record of SCH-SI; NAME=VALUE: another value of a parameter (its norms are solved again). One line per moment, with E, dE/dM and dE_xc/dtheta
for all parameters that a fit can free."""
import dataclasses
import json
import sys

import numpy as np
import wells
from nonlocalxcpw import device
from nonlocalxcpw.functionals import over_points, register
from xchole.core import compiled
from xchole.planewave.functionals import HoleModel, SmearedFunctional, interleave, to_jax
from xchole.trainval.fit.frozen import exc_and_gradient
from xchole.trainval.functional import get_adapter

AD = get_adapter("SCH-SI")
PROMOTED = tuple(k.name for k in AD.parameter_space().constants if k.fit_lower is not None)
NAMES = [q.name for q in AD.parameter_space(PROMOTED).free]


def point(record, changes):
    """The point with other values of parameters, and the matrix d(traced values)/d(free parameters), the solved norms included."""
    p = AD.point(record, verify=False, promoted=PROMOTED)
    solver = AD.derived_solver(p, tuple(NAMES))
    if changes:
        values = {**p.values, **changes}
        derived = solver.at(values)
        p = dataclasses.replace(p, vector=tuple(float({**values, **derived}[k]) for k in p.layout))
    J = solver.jacobian(p.values, p.derived)
    return p, np.array([[float(a == k) if a in NAMES else J.get(k, {}).get(a, 0.0) for k in NAMES] for a in p.layout])


class Probe(HoleModel):
    """The model at a point; keeps the inputs of its last evaluation."""
    at, last = None, None

    def __init__(self, cell):
        SmearedFunctional.__init__(self, cell)
        self.model = AD.scf_model(self.at)

    def energy(self, spins, Hn):
        x = interleave(spins, Hn)
        Probe.last = x
        e, g = over_points(self.cell, self._points, self.cell.xp.full(self.cell.n, self.cell.w), *x)
        return float(e[0]), [tuple(g[k + i] for k in (0, 2, 4, 6, 8)) for i in range(len(spins))], g[10]


if __name__ == "__main__":
    record, case, ecut, k, moments, gpu = sys.argv[1:7]
    opt = dict(x.split("=") for x in sys.argv[7:])
    pseudo = opt.pop("pseudo", "r2SCAN-reg_sr")
    xp = device.array_module(gpu == "1")
    Probe.at, M = point(record, {n: float(v) for n, v in opt.items()})
    register({"probe": Probe}, {})
    for m in moments.split(","):
        out, s, r = wells.run(case, "probe", float(ecut), m, xp, tol=3e-7, k=k, pseudo=pseudo)
        x = [np.ascontiguousarray(device.host(y)) for y in Probe.last]
        chunks = [(to_jax(np, w), list(a)) for w, a in compiled.split(np.full(s.cell.n, s.cell.w), x)]
        exc, g = exc_and_gradient(AD.energy(Probe.at), Probe.at, chunks)
        out.update(record=record, changes=opt, exc=exc, exc_scf=r["energies"]["xc"], dE_dM=0.5 * out["dmu"])
        print(json.dumps(dict(out, names=NAMES, gradient=(g[:len(M)] @ M).tolist())), flush=True)
