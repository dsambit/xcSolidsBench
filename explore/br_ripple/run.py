"""One SCF of a ripple study: PBE scaffold converged through the hooks, then the target functional in a new SCF.

    srun ... python explore/br_ripple/run.py --system Al111x5 --functional BR --ecut 40 --root DIR [--npool N]

Every iteration records the energy, QE's dr2, the ripple content of the output density and the range of v_xc; a run that does
not converge is a result (status "not converged"), not an error. Root-side fields on the z axis / planes go to profile.npz.
Mixed densities can be slightly negative in vacuum: those points are set to zero and the removed charge is recorded.
"""
import argparse
import json
import os
import time

import numpy as np
from mpi4py import MPI

from xcsb.bench import structures as st
from xcsb.functional import get
from xcsb.functional.contract import NegativeDensityError                                        # noqa: F401
from xcsb.host.evaluate import evaluate_on_grid
from xcsb.host.qe import Case, QESession
from xcsb.scf import settings

import smeared
from xcsb.scf.driver import code_provenance

A = st.BOHR_PER_ANGSTROM
SYSTEMS = {   # structure, k mesh, occupations
    "Ne": (lambda: st.box("Ne", ["Ne"], [[0, 0, 0]], 12.0), (1, 1, 1), "fixed"),
    "H2": (lambda: st.box("H2", ["H", "H"], [[0, 0, -0.7], [0, 0, 0.7]], 12.0), (1, 1, 1), "fixed"),
    "He": (lambda: st.box("He", ["He"], [[0, 0, 0]], 12.0), (1, 1, 1), "fixed"),
    "Li": (lambda: st.bcc("Li", 3.45 * A), (10, 10, 10), "smearing"),
    "Al": (lambda: st.fcc("Al", 4.05 * A), (10, 10, 10), "smearing"),
    "Pt": (lambda: st.fcc("Pt", 3.92 * A), (10, 10, 10), "smearing"),
    "Al111x5": (lambda: st.fcc111_slab("Al", 4.05 * A, 5, 12 * A), (10, 10, 1), "smearing"),
    "Pt111x5": (lambda: st.fcc111_slab("Pt", 3.92 * A, 5, 12 * A), (10, 10, 1), "smearing"),
}


def spectrum(grid, rho):
    """Shell sums of |G|^2 |rho(G)|^2 (total density, so that shells of high G are visible), 24 shells up to sqrt(ecutrho)."""
    c = np.fft.fftn(rho.sum(0)) / grid.npts
    q = np.sqrt(grid.G2)
    edges = np.linspace(0, np.sqrt(grid.ecutrho), 25)
    w = grid.G2 * np.abs(c) ** 2 * grid.volume
    return edges, np.array([w[(q > a) & (q <= b)].sum() for a, b in zip(edges[:-1], edges[1:])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True); ap.add_argument("--functional", required=True)
    ap.add_argument("--ecut", type=float, required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--npool", type=int, default=1); ap.add_argument("--maxiter", type=int, default=60)
    ap.add_argument("--beta", type=float, default=settings.MIXING_BETA)
    ap.add_argument("--mixer", choices=("broyden", "simple"), default="broyden",
                    help="simple: the target functional's phase uses in + beta K (out - in), K = G^2/(G^2 + 1) (Kerker; short waves "
                         "are not damped), so a growing short wave is an unstable fixed point and is not hidden by Broyden")
    a = ap.parse_args()
    comm = MPI.COMM_WORLD
    root = comm.Get_rank() == 0
    make, k, occ = SYSTEMS[a.system]
    case = Case(make(), a.ecut, kmesh=k, occupations=occ, start="pbe-scaffold", mixing_beta=a.beta)
    wd = os.path.join(a.root, f"{a.system}_{a.functional}_{a.ecut:g}" + ("_simple" if a.mixer == "simple" else ""))
    f = a.functional if a.functional in smeared.FORMS else get(a.functional)
    prov = {"name": f, "smeared": smeared.FORMS[f], "base": smeared.base(f).provenance} if isinstance(f, str) else f.provenance
    rec = {"system": a.system, "functional": prov, "case": case.as_dict(), "provenance": code_provenance(),
           "ranks": comm.Get_size(), "npool": a.npool, "mixer": a.mixer, "status": "running", "phases": {}}
    t0 = time.time()

    def write():
        if root:
            os.makedirs(wd, exist_ok=True)
            json.dump(rec, open(os.path.join(wd, "record.json"), "w"), indent=1, default=float)

    rec["setup_seconds"] = -time.time()
    s = QESession(case, settings.CARRIER_DFT, wd, comm, iterative=True, npool=a.npool)
    rec["setup_seconds"] += time.time()
    fields, last = {}, {}
    op = smeared.operator(f, s.lattice, s.shape, comm) if isinstance(f, str) else None

    def kerker(d):
        g = s.grid
        return np.stack([g.ifft_real(g.mask * g.G2 / (g.G2 + 1.0) * g.fft(x)) for x in d])

    def loop(func, label, simple=False):
        hist = rec["phases"].setdefault(label, {"history": [], "status": "running"})
        for it in range(1, a.maxiter + 1):
            ti = time.time()
            rho, tau = s.spin_densities()
            rho_in, tau_in, neg = rho, tau, 0.0
            if root:
                neg = float(-np.minimum(rho, 0).sum() * s.grid.weight)
                tau = np.where(rho > 0, np.maximum(tau, 0.0), 0.0)
                rho = np.maximum(rho, 0.0)
            res = (smeared.evaluate(s.grid, rho, tau, comm, func, op=op) if isinstance(func, str)
                   else evaluate_on_grid(func, s.grid, rho, tau, comm))
            s.set_potentials(res.e_xc if root else None, res.v if root else None, res.v_tau if root else None)
            td = time.time()
            s.driver.diagonalize()
            td = time.time() - td
            rho_out, tau_out = s.spin_densities()
            s.driver.mix(mix_coef=case.mixing_beta)
            conv = bool(s.driver.qepy_modules.control_flags.get_conv_elec())
            h = {"iter": it, "etot_ry": float(s.driver.embed.etotal), "dr2": float(s.driver.get_scf_error()),
                 "seconds": time.time() - ti, "seconds_eigen": td}
            if root:
                sp = spectrum(s.grid, rho)[1]
                h.update(e_xc_ry=2 * res.e_xc, negative_charge=neg, spectrum=sp.tolist(), v_min=float(res.v.min()),
                         v_max=float(res.v.max()), v_tau_min=float(res.v_tau.min()), v_tau_max=float(res.v_tau.max()))
                fields[label] = {"rho": rho.sum(0), "v": res.v[0]}
                dq = spectrum(s.grid, rho_out - rho_in)[1]                       # residual, same shells and weights
                h.update(residual_spectrum=dq.tolist(), residual_l1=float(np.abs(rho_out - rho_in).sum() * s.grid.weight),
                         residual_l2=float(np.sqrt(np.square((rho_out - rho_in).sum(0)).sum() * s.grid.weight)))        # total density, bohr^-3/2
                last.update(rho=rho_out, tau=tau_out)
            hist["history"].append(h)
            write()
            ok = bool(comm.bcast(np.isfinite(h["etot_ry"]), root=0))
            if simple and ok and it < a.maxiter:                                 # QE's own estimate does not stop this mode
                s.set_spin_densities(*((rho_in + a.beta * kerker(rho_out - rho_in), tau_in + a.beta * kerker(tau_out - tau_in))
                                       if root else (None, None)))
                s.driver.embed.finish = False
                continue
            if conv or not ok:
                break
        hist["status"] = "converged" if conv else ("not finite" if not ok else "not converged")
        return conv

    try:
        zero = np.zeros((2,) + s.shape) if root else None
        s.set_potentials(0.0 if root else None, zero, zero)
        s.driver.diagonalize()
        s.driver.mix(mix_coef=1.0)
        if loop(get("PBE"), "PBE") and a.functional != "PBE":
            s.driver.end_scf()
            loop(f, a.functional, a.mixer == "simple")
        rec["status"] = rec["phases"].get(a.functional, {"status": "PBE start failed"})["status"]
    except Exception as exc:                                              # recorded: a QE stop is a result here
        rec["status"] = f"stopped: {type(exc).__name__}: {exc}"
    rec["seconds"] = time.time() - t0
    write()
    if root:
        out = {"shell_edges": spectrum(s.grid, fields["PBE"]["rho"][None])[0], "lattice": s.lattice}
        for lab, d in fields.items():
            for key, v in d.items():
                out[f"{lab}_{key}_plane"] = v.mean((0, 1))                 # planar average along a3
                out[f"{lab}_{key}_line"] = v[0, 0]                         # the line through the origin along a3
        np.savez(os.path.join(wd, "profile.npz"), **out)
        np.savez(os.path.join(wd, "fields.npz"), **last, lattice=s.lattice, ecutrho=s.ecutrho)
        n = rec["phases"].get(a.functional, {"history": []})["history"]
        print(f"{a.system} {a.functional} {a.ecut:g} Ry: {rec['status']}, {len(n)} it, "
              f"E {n[-1]['etot_ry'] if n else float('nan'):.6f} Ry, dr2 {n[-1]['dr2'] if n else float('nan'):.1e}, {rec['seconds']:.0f} s",
              flush=True)
    comm.Barrier()


if __name__ == "__main__":
    main()
