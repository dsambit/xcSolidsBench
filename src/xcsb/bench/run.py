"""Self-consistent runs of a list of cases with the plane-wave solver, one record OUT/<case>.json each.

A record holds the case, the cell, the pseudopotential files, the commits and versions of the code, every iteration, the energies, the ranges of the
inputs and of the potential, the residual by shells of |q| and planar averages along a3; no grid data. A case whose record exists is not repeated, and
several processes (one per GPU) can work through one list: each line is locked by the process that runs it. A calculation that stops with an error
leaves a record with status "failed" and the error, and the list goes on."""
from __future__ import annotations

import dataclasses
import fcntl
import gc
import importlib.metadata
import json
import os
import platform
import subprocess
import time
import traceback

import numpy as np

from ..planewave import device
from ..planewave.crystal import Crystal, Pseudo
from ..planewave.device import host
from ..planewave.functionals import functional
from ..planewave.solver import System, scf
from ..pseudo import check_element
from .cases import Case


def commit(module):
    """The git commit of an imported package's source, with "+" if tracked files differ from it."""
    git = lambda *a: subprocess.run(["git", "-C", os.path.dirname(module.__file__), *a], capture_output=True, text=True).stdout.strip()    # noqa: E731
    return git("rev-parse", "HEAD") + ("+" if git("status", "--porcelain", "-uno") else "")


def provenance(case: Case, files: dict):
    import xcsb
    import xchole
    x = case.structure
    return dict(code="xcsb.planewave", case=dataclasses.asdict(case), commits=dict(xcsb=commit(xcsb), xchole=commit(xchole)),
                versions={p: importlib.metadata.version(p) for p in ("numpy", "scipy", "jax", "pyscf")}, host=platform.node(),
                started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), structure=dict(name=x.name, lattice_bohr=x.lattice.tolist(), labels=list(x.labels), frac=x.frac.tolist()),
                pseudopotentials={e: {k: f[k] for k in ("file", "sha256", "z_valence")} for e, f in files.items()},
                system=case.system, functional=case.functional, ecut_ry=case.ecut, kmesh=list(case.k), atoms=x.nat)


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
        out["planar"]["residual"] = plane(r["residual"][0, 0])
    return out


def build(case: Case, xp, kernel=None) -> System:
    x = case.structure
    elements = [x.elements[label] for label in x.labels]
    cell = Crystal(x.lattice, x.frac, elements, case.ecut / 2, case.k, xp, kinds=x.labels)
    moments = [case.moments.get(label, 0.0) for label in x.labels] if case.moments else None
    pseudos = {e: Pseudo(check_element(e)["path"]) for e in dict.fromkeys(elements)}
    return System(cell, pseudos, lambda c: functional(case.functional, c), sigma=case.smearing / 2, nspin=2 if moments else 1, moments=moments, kernel=kernel)


def moments(s, r):
    """(total, absolute) magnetic moment of the cell in Bohr magnetons: the integrals of m and |m|, m = rho_up - rho_down."""
    m = r["fields"][0]["rho"] - r["fields"][-1]["rho"]
    return s.cell.w * float(m.sum()), s.cell.w * float(abs(m).sum())


def solve(case: Case, xp, log=print, kernel=None):
    """(record, result of scf) of one case; kernel: solver.System."""
    record = provenance(case, {e: check_element(e) for e in case.structure.elements.values()})
    t0 = time.time()
    s = build(case, xp, kernel)
    cell, setup = s.cell, time.time() - t0
    record.update(grid=list(cell.shape), kpoints=len(cell.kpoints), bands=s.nbnd, plane_waves=max(o.npw for o in s.k), rank=s.G.rank,
                  device="cpu" if xp is np else "gpu", setup_seconds=setup)
    log(f"{case.name}: grid {cell.shape}, {len(cell.kpoints)} k, {s.nbnd} bands, {record['plane_waves']} plane waves, rank {s.G.rank}, set up in {setup:.1f} s")
    r = scf(s, tol=case.tol, maxiter=case.maxiter, log=log)

    def seconds(f, repeat=6):                                       # of one call, per band; all bands of one k-point
        t = []
        for _ in range(repeat):
            t.append(s.now())
            f()
            t[-1] = (s.now() - t[-1]) / s.nbnd
        return min(t)
    o, pot = s.k[-1], r["pots"][0]
    record.update(report(s, r), energy_ry=2 * r["energies"]["total"], rank_fitted=s.G.rank, h_applications=sum(h["applied"] for h in r["history"]),
                  seconds_per_full_h_band=seconds(lambda: s.apply(o, o.c[0], pot)), seconds_per_local_h_band=seconds(lambda: s.local(o, o.c[0], pot["V"])),
                  memory_gb=device.memory_gb(xp), nspin=s.nspin, moment=moments(s, r)[0], absolute_moment=moments(s, r)[1])
    log(f"{r['status']} in {r['iterations']} iterations, E {record['energy_ry']:.8f} Ry, {r['seconds']:.0f} s")
    return record, r


def write(path, record):
    with open(path + ".part", "w") as f:
        json.dump(record, f, indent=1, default=float)
    os.replace(path + ".part", path)


def run(lines, out, gpu=False, log=lambda m: print(m, flush=True)):
    """Runs the cases of all lines (cases.parse) that have no record in the folder out yet; returns the names of those that stopped with an error. The cases of
    one line are one curve: they run one after the other in one process, with the gradient kernel fitted in the first one (record: kernel_from)."""
    xp, failed = device.array_module(gpu), []
    os.makedirs(out, exist_ok=True)
    for line in lines:
        lock = os.path.join(out, line[0].name + (f"_and_{len(line) - 1}_more" if len(line) > 1 else "") + ".lock")
        with open(lock, "w") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                log(f"{line[0].name}: runs in another process")
                continue
            kernel, origin = None, None
            for case in line:
                path = os.path.join(out, case.name + ".json")
                if os.path.exists(path):
                    log(f"{case.name}: has a record")
                    continue
                try:
                    record, r = solve(case, xp, log, kernel)
                    kernel, origin = r["kernel"], origin or case.name
                    record["kernel_from"] = origin if hasattr(kernel, "fitted") else None
                except Exception:
                    failed.append(case.name)
                    record = dict(case=dataclasses.asdict(case), status="failed", error=traceback.format_exc())
                    log(record["error"])
                write(path, record)
                r = None
                gc.collect()
                device.release(xp)
            os.remove(lock)
    return failed
