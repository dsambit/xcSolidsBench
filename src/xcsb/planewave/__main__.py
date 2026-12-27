"""Self-consistent runs of the plane-wave solver (this package's own code, not Quantum ESPRESSO; the records say so):

    python -m xcsb.planewave --system Al111x5 --functional SCH-SI --ecut 100 --out DIR [--kmesh 10 10 1] [--tol 1e-6] [--gpu]

ecut in Ry. Writes DIR/<system>_<functional>_<ecut>.json: every iteration, the energies, the ranges of the inputs and of the potential, the residual
by shells of |q|, planar averages along a3 (no grid data). The structures and k meshes are those of docs/brSmearedLaplacian."""
import argparse
import json
import os
import time

import numpy as np

from ..bench import structures as st
from ..pseudo import check_element
from . import device
from .crystal import Crystal, Pseudo
from .device import host
from .functionals import functional
from .solver import System, scf

A = st.BOHR_PER_ANGSTROM
SYSTEMS = {"Al": (lambda: st.fcc("Al", 4.05 * A), (10, 10, 10)), "Li": (lambda: st.bcc("Li", 3.45 * A), (10, 10, 10)),
           "Pt": (lambda: st.fcc("Pt", 3.92 * A), (10, 10, 10)), "Al111x5": (lambda: st.fcc111_slab("Al", 4.05 * A, 5, 12 * A), (10, 10, 1)),
           "Pt111x5": (lambda: st.fcc111_slab("Pt", 3.92 * A, 5, 12 * A), (10, 10, 1))}


def shells(cell, f, n=24):
    """(edges, sum_q |f(q)|^2 q^2 Omega per shell of |q|) of a field: where a ripple grows."""
    c2 = host(cell.xp.abs(cell.to_q(f)) ** 2) * cell.volume * np.where((cell.m[2] == 0) | (2 * cell.m[2] == cell.shape[2]), 1, 2) * host(cell.sphere)
    q = np.sqrt(host(cell.q2))
    edges = np.linspace(0, np.sqrt(8 * cell.ecut), n + 1)
    return edges.tolist(), np.histogram(q, bins=edges, weights=c2 * q * q)[0].tolist()


def report(s, r):
    cell, x, v = s.cell, r["fields"][0], r["potential"][0]
    out = {k: r[k] for k in ("status", "iterations", "energies", "history", "seconds", "full_residual")}
    rng = lambda f: [float(f.min()), float(f.max())]                                                             # noqa: E731
    dense = x["rho"] > 1e-3
    tw = (x["p"] ** 2).sum(0) / (8 * cell.xp.maximum(x["rho"], 1e-60))
    vh = s.v_loc + s.hartree(r["fields"][0]["rho"] + r["fields"][-1]["rho"])
    vx = v["V"] - vh                                                                             # the multiplicative part of the xc potential
    out["ranges"] = dict(rho=rng(x["rho"]), v_xc=rng(vx), v_xc_dense=rng(vx[dense]), v_p=rng(v["vp"]), v_t=rng(v["vt"]), v_t_dense=rng(v["vt"][dense]),
                         min_t_minus_tw=float((x["t"] - tw).min()))
    plane = lambda f: host(f.reshape(cell.shape).mean((0, 1))).tolist()                                         # noqa: E731
    out["planar"] = dict(z=(np.arange(cell.shape[2]) / cell.shape[2] * np.linalg.norm(cell.A[2])).tolist(), rho=plane(x["rho"]), v_xc=plane(vx),
                         v_t=plane(v["vt"]))
    out["shell_edges"], out["density_shells"] = shells(cell, x["rho"])
    if r["residual"] is not None:
        out["residual_shells"] = shells(cell, r["residual"][0, 0])[1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=sorted(SYSTEMS)); ap.add_argument("--functional", required=True)
    ap.add_argument("--ecut", type=float, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--kmesh", type=int, nargs=3); ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--maxiter", type=int, default=60); ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    xp = device.array_module(a.gpu)
    make, k = SYSTEMS[a.system]
    t0, x = time.time(), make()
    pdir = os.environ.get("XCSB_PSEUDO_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "..", "pseudo", "sg15-1.2"))
    el = [x.elements[lab] for lab in x.labels]
    cell = Crystal(x.lattice, x.frac, el, a.ecut / 2, a.kmesh or k, xp)
    s = System(cell, {e: Pseudo(check_element(e, pdir)["path"]) for e in dict.fromkeys(el)}, lambda c: functional(a.functional, c))
    print(f"xcsb.planewave: {a.system} {a.functional} {a.ecut:g} Ry: grid {cell.shape}, {len(cell.kpoints)} k, {s.nbnd} bands, "
          f"{max(o.npw for o in s.k)} plane waves, rank {s.G.rank}, set up in {time.time() - t0:.1f} s", flush=True)
    setup = time.time() - t0
    rank = s.G.rank
    r = scf(s, tol=a.tol, maxiter=a.maxiter, log=lambda m: print(m, flush=True))
    rec = dict(code="xcsb.planewave", system=a.system, functional=a.functional, ecut_ry=a.ecut, kmesh=list(a.kmesh or k), grid=list(cell.shape),
               kpoints=len(cell.kpoints), bands=s.nbnd, plane_waves=max(o.npw for o in s.k), rank=rank, rank_fitted=s.G.rank, atoms=len(x.frac),
               device="gpu" if a.gpu else "cpu", energy_ry=2 * r["energies"]["total"], **report(s, r))
    def seconds(f, repeat=6):                                       # of one call, per band; all bands of one k-point
        t = []
        for _ in range(repeat):
            t.append(s.now())
            f()
            t[-1] = (s.now() - t[-1]) / s.nbnd
        return min(t)
    o, pot = s.k[-1], r["pots"][0]
    rec.update(seconds_per_full_h_band=seconds(lambda: s.apply(o, o.c[0], pot)), seconds_per_local_h_band=seconds(lambda: s.local(o, o.c[0], pot["V"])))
    rec.update(setup_seconds=setup, h_applications=sum(h["applied"] for h in r["history"]), tol_ha=a.tol)
    rec["memory_gb"] = device.memory_gb(xp)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rec, open(os.path.join(a.out, f"{a.system}_{a.functional}_{a.ecut:g}.json"), "w"), indent=1, default=float)
    print(f"{r['status']} in {r['iterations']} iterations, E {rec['energy_ry']:.8f} Ry, {r['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
