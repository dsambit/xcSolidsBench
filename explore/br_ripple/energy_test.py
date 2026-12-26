"""Is a converged state a minimum? Second-order energy change when all orbitals are multiplied by 1 + eps h(r), h real:

    dE2 = sum_s int rho_s |grad h|^2 (1 + v_tau) / 2  +  [E_xc(X + dX) + E_xc(X - dX) - 2 E_xc(X)] / (2 eps^2)  +  E_H[d rho] / eps^2

with the first-order field changes d rho = 2 eps h rho, d tau = 2 eps h tau + eps grad h . grad rho / 2 (the remaining second-order
terms cancel against the orthonormality of the orbitals at a stationary state; on another density, e.g. the PBE one, it is the
second variation alone; left out: the nonlocal pseudopotential's
commutator, which has no factor k^2). h = W(r) cos(k z), W = 1 ("all") or a Gaussian of width S at the point where the energy
density is most concave in the Laplacian ("spot"). R = (xc + Hartree + v_tau part) / kinetic: R < -1 means that the ripple lowers
the total energy, i.e. the state is not a minimum.

    srun ... python energy_test.py FUNCTIONAL RUN_DIR [RUN_DIR ...]          (k values are shared among the ranks)
"""
import os
import sys

import numpy as np
from mpi4py import MPI

import smeared
from xcsb.functional import get
from xcsb.functional.contract import PointInputs
from xcsb.grid.spectral import SpectralGrid
from xcsb.parallel.mpi import SerialComm

S = 1.8
SerialComm.alltoall = getattr(SerialComm, "alltoall", lambda self, x: x)


def test(name, path, comm):
    d = np.load(path + "/fields.npz")
    base = smeared.base(name) if name in smeared.FORMS else get(name)
    rho, tau = np.maximum(d["rho"], 1e-14), np.maximum(d["tau"], 0.0)
    g = SpectralGrid(d["lattice"], rho.shape[1:], float(d["ecutrho"]))
    op = smeared.operator(name, g.lattice, g.shape, SerialComm()) if name in smeared.FORMS else None
    n, w, zero = g.npts, g.weight, np.zeros((2, 6, g.npts))
    lap_on = base.uses_laplacian

    def point(r, t):
        gr, lap, _ = g.derivatives(r, laplacian=lap_on and op is None, hessian=False)
        flat = np.ascontiguousarray(r.reshape(2, n))
        L = op.forward(flat, np.ascontiguousarray((gr ** 2).sum(1).reshape(2, n))) if op else (lap.reshape(2, n) if lap_on else np.zeros((2, n)))
        return PointInputs(flat, np.ascontiguousarray(gr.reshape(2, 3, n)), np.ascontiguousarray(t.reshape(2, n)),
                           np.ascontiguousarray(L), zero)
    x0 = point(rho, tau)
    o0 = base.evaluate(x0)
    e0, vt = o0.extra["e"], o0.d_tau.reshape(rho.shape)
    grad = x0.grad.reshape((2, 3) + g.shape)
    z = g.points()[2]
    kcut = np.sqrt(float(d["ecutrho"]) / 4)
    spots = {"all": np.ones(g.shape)}
    if lap_on:                                                  # concavity at a point: q = -4 rho e_LL, 1/k_c^2 of a local ripple
        s = 1e-3 * np.maximum(x0.rho, 1e-9) ** (5 / 3)
        dl = [base.evaluate(PointInputs(x0.rho, x0.grad, x0.tau, x0.lapl + q * s, zero)).d_lapl for q in (1, -1)]
        q = np.where(x0.rho > 1e-5, -4 * x0.rho * (dl[0] - dl[1]) / (2 * s), 0.0)[0].reshape(g.shape)
        window = np.exp(-g.G2 * S ** 2 / 2)
        smooth = g.ifft_real(window * g.fft(rho[0] * q)) / np.maximum(g.ifft_real(window * g.fft(rho[0])), 1e-6)
        i = np.unravel_index(np.argmax(smooth), g.shape)
        delta = np.zeros(g.shape); delta[i] = 1.0
        W = g.ifft_real(np.exp(-g.G2 * S ** 2 / 2) * g.fft(delta))
        spots["spot"] = W / W.max()
        if comm.Get_rank() == 0:
            p = g.points()[:, i[0], i[1], i[2]]
            f = float(np.sum(rho[0] * (q > 0)) / np.sum(rho[0]))
            over = [float(np.sum(rho[0] * (q * k ** 2 > 1)) / np.sum(rho[0])) for k in (0.5 * kcut, kcut)]
            print(f"{os.path.basename(path)} [{name}] electron fraction with e concave in L: {f:.4f}; with a local critical wave below "
                  f"kmax/2: {over[0]:.4f}, below kmax = {kcut:.1f}: {over[1]:.4f}", flush=True)
            print(f"{os.path.basename(path)} [{name}] spot at z = {p[2]:.2f} bohr, rho_s {rho[0][i]:.2e}, local k_c "
                  f"{1 / np.sqrt(max(smooth[i], 1e-12)):.2f} 1/bohr", flush=True)
    c, kmax = g.lattice[2, 2], np.sqrt(float(d["ecutrho"]) / 4)
    ms = np.unique(np.round(np.linspace(0.12, 1.0, 12) * kmax * c / (2 * np.pi)).astype(int))
    out = []
    for q, (lab, m) in enumerate([(l, m) for l in spots for m in ms]):
        if q % comm.Get_size() != comm.Get_rank():
            continue
        k = 2 * np.pi * m / c
        h = spots[lab] * np.cos(k * (z - (g.points()[2][np.unravel_index(np.argmax(spots[lab]), g.shape)] if lab == "spot" else 0)))
        dh = g.derivatives(h, laplacian=False, hessian=False)[0]
        eps = 0.01 / k ** 2
        dr = np.stack([g.project(2 * h * rho[s]) for s in range(2)])
        dt = np.stack([g.project(2 * h * tau[s] + 0.5 * (dh * grad[s]).sum(0)) for s in range(2)])
        e2 = sum(base.evaluate(point(rho + s * eps * dr, tau + s * eps * dt)).extra["e"] - e0 for s in (1, -1))
        kin = 0.5 * w * float(((rho * (dh ** 2).sum(0))).sum())
        kvt = 0.5 * w * float(((rho * vt * (dh ** 2).sum(0))).sum())
        c_ = np.fft.fftn(dr.sum(0)) / n
        har = 2 * np.pi * g.volume * float(np.sum(np.where(g.G2 > 0, np.abs(c_) ** 2 / np.where(g.G2 > 0, g.G2, 1), 0)))
        out.append((lab, k, kin, float(e2.sum()) * w / (2 * eps ** 2) + kvt, har))
    out = sorted(sum(comm.gather(out, root=0) or [], []))
    if comm.Get_rank() == 0:
        for lab in spots:
            rows = [r for r in out if r[0] == lab]
            print(f"{os.path.basename(path)} [{name}] {lab:4s} k^2(Ry) " + " ".join(f"{r[1] ** 2:7.1f}" for r in rows))
            print(f"{'':{len(os.path.basename(path)) + len(name) + 3}s} {lab:4s} R       " + " ".join(f"{(r[3] + r[4]) / r[2]:7.3f}" for r in rows), flush=True)


if __name__ == "__main__":
    for p in sys.argv[2:]:
        try:
            test(sys.argv[1], p.rstrip("/"), MPI.COMM_WORLD)
        except FileNotFoundError as exc:
            print("missing", exc)
