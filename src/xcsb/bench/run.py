"""Self-consistent runs of a list of cases with the plane-wave solver, one record OUT/<case>.json each.

A record holds the case, the cell, the pseudopotential files, the commits and versions of the code, every iteration, the energies, the ranges of the
inputs and of the potential, the residual by shells of |q| and planar averages along a3; no grid data. A case whose record exists is not repeated, and
several processes (one per GPU) can work through one list: each line is locked by the process that runs it. Or the processes of an MPI launch share every
case (nonlocalxcpw.parallel). A calculation that stops with an error leaves a record with status "failed" and the error, and the list goes on; with several
processes on one case the error ends all of them, since the others would wait for ever, and the same command continues the list."""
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
import xchole.planewave  # noqa: F401  makes SCH-SI and metaVV10 known to the solver
from nonlocalxcpw import device, parallel
from nonlocalxcpw.crystal import Crystal, Pseudo
from nonlocalxcpw.device import host
from nonlocalxcpw.functionals import functional
from nonlocalxcpw.solver import System, scf

from ..data import read
from ..pseudo import check_element
from .cases import SYSTEMS, Case
from .structures import BOHR_PER_ANGSTROM

HARTREE_EV = 27.211386246


def commit(module):
    """The git commit of an imported package's source, with "+" if tracked files differ from it."""
    git = lambda *a: subprocess.run(["git", "-C", os.path.dirname(module.__file__), *a], capture_output=True, text=True).stdout.strip()    # noqa: E731
    return git("rev-parse", "HEAD") + ("+" if git("status", "--porcelain", "-uno") else "")


def provenance(case: Case, files: dict):
    import xcsb
    import nonlocalxcpw
    import xchole
    x = case.structure
    return dict(code="nonlocalxcpw", case=dataclasses.asdict(case), commits=dict(xcsb=commit(xcsb), nonlocalxcpw=commit(nonlocalxcpw), xchole=commit(xchole)),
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
    dense, gradients = x["rho"] > 1e-3, v["vp"] is not None                                      # a functional of the density alone has no other fields
    vh = s.v_loc + s.hartree(r["fields"][0]["valence"] + r["fields"][-1]["valence"])
    vx = v["V"] - vh                                                                             # the multiplicative part of the xc potential
    out["ranges"] = dict(rho=rng(x["rho"]), v_xc=rng(vx), v_xc_dense=rng(vx[dense]))
    if gradients:
        tw = (x["p"] ** 2).sum(0) / (8 * cell.xp.maximum(x["rho"], 1e-60))
        out["ranges"].update(v_p=rng(v["vp"]), v_t=rng(v["vt"]), v_t_dense=rng(v["vt"][dense]), min_t_minus_tw=float((x["t"] - tw).min()))
    plane = lambda f: host(f.reshape(cell.shape).mean((0, 1))).tolist()                                         # noqa: E731
    out["planar"] = dict(z=(np.arange(cell.shape[2]) / cell.shape[2] * np.linalg.norm(cell.A[2])).tolist(), rho=plane(x["rho"]), v_xc=plane(vx),
                         **(dict(v_t=plane(v["vt"])) if gradients else {}))
    out["shell_edges"], out["density_shells"] = shells(cell, x["rho"])
    if r["residual"] is not None:
        out["residual_shells"] = shells(cell, r["residual"][0, 0])[1]
        out["planar"]["residual"] = plane(r["residual"][0, 0])
    return out


def build(case: Case, xp, kernel=None, comm=parallel.One(), grid=None) -> System:
    x = case.structure
    elements = [x.elements[label] for label in x.labels]
    cell = Crystal(x.lattice, x.frac, elements, case.ecut / 2, case.k, xp, kinds=x.labels, comm=comm, ratio=case.ratio, symmetry=SYSTEMS[case.system].symmetry)
    moments = [case.moments.get(label, 0.0) for label in x.labels] if case.moments else None
    pseudos = {e: Pseudo(check_element(e, case.pseudo)["path"]) for e in dict.fromkeys(elements)}
    return System(cell, pseudos, lambda c: functional(case.functional, c), sigma=case.smearing / 2, nspin=2 if moments else 1, moments=moments, kernel=kernel, grid=grid,
                  fixed_moment=case.fixed, seed=case.seed)


BAND_STEP = 0.025                    # 2 pi / a: the distance of two k-points on a line; an extremum between two points, with the mass 0.2, is missed by 3 meV at most for a = 5.4 A


def band_energies(s, r, case):
    """The band energies (eV) on the lines of the case in the final potential of scf, and the gap between the highest occupied and the lowest empty level of them and of the k mesh:
    of a crystal without spin polarization whose bands are all full or empty; negative where they overlap."""
    from nonlocalxcpw.solver import bands
    if s.nspin == 2 or s.nel % 2:
        raise ValueError(f"{case.name}: a gap needs an even number of electrons and no spin polarization")
    k = np.concatenate([np.linspace(a, b, int(np.ceil(np.linalg.norm(np.subtract(b, a)) / BAND_STEP)) + 1) for a, b in case.lines])      # units of 2 pi / a
    a, n = case.geometry["a"] * BOHR_PER_ANGSTROM, int(s.nel / 2)
    k = np.unique(k.round(9), axis=0)
    x = bands(s, r["pots"], k @ case.structure.lattice.T / a, n + 4)
    e, mesh = HARTREE_EV * x["eigenvalues"][:, 0], HARTREE_EV * r["eigenvalues"][:, 0]
    top, low = max(e[:, n - 1].max(), mesh[:, n - 1].max()), min(e[:, n].min(), mesh[:, n].min())
    return dict(k=k.tolist(), eigenvalues_ev=(e - top).tolist(), occupied=n, gap_ev=float(low - top), gap_of_the_mesh_ev=float(mesh[:, n].min() - mesh[:, n - 1].max()),
                k_top=k[e[:, n - 1].argmax()].tolist(), k_bottom=k[e[:, n].argmin()].tolist(), direct_gap_at_gamma_ev=float(e[0, n] - e[0, n - 1]) if not k[0].any() else None,
                residual=x["residual"])


def moments(s, r):
    """(total, absolute) magnetic moment of the cell in Bohr magnetons: the integrals of m and |m|, m = rho_up - rho_down."""
    m = r["fields"][0]["rho"] - r["fields"][-1]["rho"]
    return s.cell.w * float(m.sum()), s.cell.w * float(abs(m).sum())


def local_moments(s, r, x):
    """[dict(label, spheres {radius (bohr): moment})] of the atoms of structure x whose element has radii in data/spheres.csv: the integral of m in the sphere, exact for the plane waves of m:
    sum_q m(q) exp(iq.R) 4 pi r^3 j1(qr) / (qr). The local moment is a definition, not an observable; the two radii show how much depends on it."""
    radii, c, xp, out = read("spheres"), s.cell, s.cell.xp, []
    m = c.to_q(r["fields"][0]["rho"] - r["fields"][-1]["rho"]) * c.inside * xp.asarray(np.where(c.m[2] == 0, 1.0, 2.0))           # the half space counts twice
    q = xp.sqrt(c.q2)
    for label, f in zip(x.labels, x.frac):
        if x.elements[label] in radii:
            wave, inside = (m * xp.exp(1j * (xp.asarray(f @ x.lattice) @ c.q))).real, {}
            for name in ("middle", "large"):
                a = float(radii[x.elements[label]][name])
                z = xp.where(q > 0, q * a, 1.0)
                inside[f"{a:g}"] = float((wave * 4 * np.pi * a ** 3 * xp.where(q > 0, (xp.sin(z) - z * xp.cos(z)) / z ** 3, 1 / 3)).sum())
            out.append(dict(label=label, spheres=inside))
    return out


def solve(case: Case, xp, log=print, kernel=None, comm=parallel.One(), grid=None):
    """(record, result of scf) of one case; kernel, grid: solver.System."""
    record = provenance(case, {e: check_element(e, case.pseudo) for e in case.structure.elements.values()})
    t0 = time.time()
    s = build(case, xp, kernel, comm, grid)
    cell, setup = s.cell, time.time() - t0
    record.update(grid=list(cell.shape), kpoints=len(cell.kpoints), bands=s.nbnd, plane_waves=max(s.npw), rank=s.G.rank, processes=dict(groups=s.grid[0], ranks_per_group=s.grid[1]),
                  device="cpu" if xp is np else "gpu", setup_seconds=setup)
    log(f"{case.name}: grid {cell.shape}, {len(cell.kpoints)} k, {s.nbnd} bands, {record['plane_waves']} plane waves, rank {s.G.rank}, set up in {setup:.1f} s"
        + (f", {comm.size} processes: {s.grid[0]} groups of {s.grid[1]}" if comm.size > 1 else ""))
    r = scf(s, tol=case.tol, maxiter=case.maxiter, log=log)

    def seconds(f, repeat=6):                                       # of one call, per band; all bands of one k-point
        t = []
        for _ in range(repeat):
            t.append(s.now())
            f()
            t[-1] = (s.now() - t[-1]) / s.nbnd
        return min(t)
    o = s.k[-1]
    pot = r["pots"][o.spin]
    record.update(report(s, r), energy_ry=2 * r["energies"]["total"], rank_fitted=s.G.rank, h_applications=sum(h["applied"] for h in r["history"]),
                  seconds_per_full_h_band=seconds(lambda: s.apply(o, o.c, pot)), seconds_per_local_h_band=seconds(lambda: s.apply(o, o.c, dict(V=pot["V"], vp=None))),
                  memory_gb=comm.largest(device.memory_gb(xp) or 0.0) or None, nspin=s.nspin, moment=moments(s, r)[0], absolute_moment=moments(s, r)[1],
                  slope_mha=None if case.fixed is None else 500 * float(r["fermi"][0] - r["fermi"][-1]))
    if s.nspin == 2:
        record["local_moments"] = local_moments(s, r, case.structure)
    if case.bands and r["status"] == "converged":
        record["bands"] = band_energies(s, r, case)
        log(f"gap {record['bands']['gap_ev']:.3f} eV")
    log(f"{r['status']} in {r['iterations']} iterations, E {record['energy_ry']:.8f} Ry, {r['seconds']:.0f} s")
    return record, r


def write(path, record):
    part = f"{path}.{os.getpid()}.part"
    with open(part, "w") as f:
        json.dump(record, f, indent=1, default=float)
    os.replace(part, path)


def run(lines, out, gpu=False, mpi=False, grid=None, log=lambda m: print(m, flush=True)):
    """Runs the cases of all lines (cases.parse) that have no record in the folder out yet; returns the names of those that stopped with an error. The cases of
    one line are one curve: they run one after the other in one process, with the gradient kernel fitted in the first one (record: kernel_from).
    mpi: the processes of the MPI launch share every case, as grid = (groups, ranks per group) or as parallel.process_grid says."""
    xp, failed = device.array_module(gpu), []
    comm = parallel.world(xp) if mpi else parallel.One()
    say = log if comm.rank == 0 else lambda m: None
    os.makedirs(out, exist_ok=True)

    def taken(f):
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False
    for line in lines:
        lock = os.path.join(out, line[0].name + (f"_and_{len(line) - 1}_more" if len(line) > 1 else "") + ".lock")
        with open(lock, "w") as f:
            if comm.first(lambda: taken(f)):
                say(f"{line[0].name}: runs in another process")
                continue
            kernel, origin = None, None
            for case in line:
                path = os.path.join(out, case.name + ".json")
                if comm.first(lambda: os.path.exists(path)):
                    say(f"{case.name}: has a record")
                    continue
                try:
                    record, r = solve(case, xp, say, kernel, comm, grid)
                    kernel, origin = r["kernel"], origin or case.name
                    record["kernel_from"] = origin if hasattr(kernel, "fitted") else None
                    if comm.rank == 0:
                        write(path, record)
                except Exception:
                    failed.append(case.name)
                    record = dict(case=dataclasses.asdict(case), status="failed", error=traceback.format_exc())
                    log(f"process {comm.rank}: {record['error']}")
                    write(path, record)
                    comm.abort()
                r = None
                gc.collect()
                device.release(xp)
            if comm.rank == 0:
                os.remove(lock)
    return failed
