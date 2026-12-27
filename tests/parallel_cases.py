"""The checks of test_parallel.py on the processes of one MPI launch (four or more): mpiexec -n 4 python tests/parallel_cases.py [--gpu]; on Perlmutter
scripts/perlmutter/job_planewave.sh runs them with one GPU per process. Every rank compares with its own calculation in one process. All exchanges go through
checked.Checked: ranks that call different ones, or with different sizes, are an error and not a deadlock."""
import gc
import os
import sys

import numpy as np

from checked import Checked, mismatches_are_errors
from toys import SmearedToy

from xcsb.planewave import device, parallel
from xcsb.planewave.crystal import Crystal, Pseudo
from xcsb.planewave.functionals import functional
from xcsb.planewave.kernels import SmearedGradient
from xcsb.planewave.pairs import PairKernel
from xcsb.planewave.solver import System, scf

HERE = os.path.dirname(os.path.abspath(__file__))
UPF = os.path.join(os.environ.get("XCSB_PSEUDO_DIR") or os.path.join(HERE, "..", "pseudo", "sg15-1.2"), "Al_ONCV_PBE-1.2.upf")
FCC = 0.5 * 7.65 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
xp = device.array_module("--gpu" in sys.argv)
world = Checked(parallel.world(xp).comm, xp)


ECUT = 0.5 * 16 * (2 * np.pi / 7.65) ** 2                               # the waves (400) of the Gamma point lie on the sphere: in or out by rounding


def exchanges(comm):
    """deal and collect are inverse, for host and device arrays, more or fewer vectors than ranks, and both precisions."""
    for module in (np, xp):
        for m, n in ((7, 23), (2, 23), (5, 3)):
            for dtype in (np.complex128, np.complex64):
                x = (np.random.default_rng(0).normal(size=(m, n, 2)) @ [1, 1j]).astype(dtype)
                y = comm.deal(module.asarray(x[:, comm.part(n)]), n)
                assert np.array_equal(device.host(y), x[comm.own]) and y.dtype == dtype
                assert np.array_equal(device.host(comm.collect(y, m)), x[:, comm.part(n)])
                assert abs(device.host(comm.total(module.asarray(x[:, comm.part(n)]).sum(1))) - x.sum(1)).max() < 1e-12 + 1e-5 * (dtype == np.complex64)
    assert comm.total(xp.zeros((3, 0), complex)).shape == (3, 0) and comm.deal(xp.zeros((0, 2), complex), 5 * comm.size).shape == (0, 5 * comm.size)
    parts = comm.comm.allgather(comm.part(1000))                                         # they cover everything once, and begin at aligned addresses
    assert [i for p in parts for i in range(1000)[p]] == list(range(1000)) and all(p.start % 16 == 0 for p in parts)
    for module in (np, xp):                                                              # a process without terms transforms an empty batch
        cell = Crystal(FCC, np.zeros((0, 3)), [], 6.0, xp=module, symmetry=False)
        assert cell.to_r(cell.to_q(module.zeros((0, cell.n)))).shape == (0, cell.n)
    try:
        comm.first(lambda: 1 / 0)
        raise AssertionError("an error on rank 0 did not reach this rank")
    except (ZeroDivisionError, RuntimeError):                                             # on rank 0, on the others
        pass
    e, u = comm.first(lambda: (3 + comm.rank, xp.arange(4.0) + comm.rank))
    assert e == 3 and np.array_equal(device.host(u), np.arange(4.0)) and comm.largest(comm.rank) == comm.size - 1


def pair_kernel(comm):
    """The integral of a VV10-type kernel, whose terms the processes share, against one process."""
    out = []
    for c in (parallel.One(), comm):
        cell = Crystal(FCC, np.zeros((0, 3)), [], 6.0, xp=xp, symmetry=False, comm=c)
        n = 1e-3 + 0.03 * xp.asarray(np.random.default_rng(1).random(cell.n))
        K = PairKernel(cell, 9.0)
        omega, kappa = xp.sqrt(4 * np.pi / 3 * n + 1e-4), K.k0 * (n / (9 * np.pi)) ** (1 / 6)
        out.append(K.integral(K.factors(omega, kappa), n))
    assert abs(out[0] - out[1]).max() < 1e-12 * abs(out[0]).max()


def freed_at_different_times(comm):
    """Ranks that drop their communicators at different moments, as the garbage collector does, do not wait for each other."""
    for color in (0, comm.rank % 2):
        part = type(comm)(comm.comm.Split(color, comm.rank), xp)
        part.total(xp.ones(3))
        if comm.rank % 2:
            del part
            gc.collect()
        assert float(comm.total(xp.ones(3))[0]) == comm.size
        part = None
    assert comm.split(0) is comm.split(0)


def run(name, k, nspin, nbnd, comm=parallel.One(), grid=None, kernel=None):
    cell = Crystal(FCC * (1 + 2.3e-16 * comm.rank), [[0, 0, 0]], ["Al"], ECUT, k, xp, comm=comm)                       # the ranks' inputs differ in the last bits
    s = System(cell, {"Al": Pseudo(UPF)}, lambda c: functional(name, c), sigma=0.01, nspin=nspin, moments=[1.0] if nspin == 2 else None, nbnd=nbnd, grid=grid,
               kernel=kernel and kernel(np.sqrt(2 * cell.ecut) * 1.0001, xp))
    return s, scf(s, tol=1e-6, log=lambda *_: None)


def same_result(name, k, nspin, nbnd, grids, kernel=None, tol=1e-10, noise=2e-16):
    """A run on several processes against one: energy (to tol, Ha), eigenvalues of the occupied bands, density, residual, number of steps."""
    _, a = run(name, k, nspin, nbnd, kernel=kernel)
    for grid in grids:
        n = grid[0] * grid[1]
        comm = world.split(int(world.rank < n))
        comm.noise = noise
        if world.rank < n:
            s, b = run(name, k, nspin, nbnd, comm, grid, kernel)
            on = a["occupations"] > 1e-6
            d = dict(energy=abs(a["energies"]["total"] - b["energies"]["total"]), levels=np.abs(a["eigenvalues"] - b["eigenvalues"])[on].max(),
                     density=float(abs(a["fields"][0]["rho"] - b["fields"][0]["rho"]).max()), steps=abs(a["iterations"] - b["iterations"]))
            if comm.rank == 0:
                print(name, k, nspin, grid, b["status"], a["iterations"], d, f"residual {b['full_residual']:.1e}", flush=True)
            assert b["status"] == "converged" and b["full_residual"] < 1e-6
            assert d["energy"] < tol and d["levels"] < 1e-6 and d["density"] < 1e-6 and d["steps"] <= 1
            assert all(o.c.shape[1] < o.npw / grid[1] + 16 for o in s.k)                                         # a rank holds its share of the coefficients
        world.comm.Barrier()


if __name__ == "__main__":
    mismatches_are_errors(world)
    exchanges(world)
    pair_kernel(world)
    freed_at_different_times(world)
    if os.path.exists(UPF):
        same_result("PBE", (2, 2, 2), 1, 7, [(3, 1), (1, 3), (2, 2)])                                                 # 3 k-points; 7 bands on 3 and on 2 ranks
        double = lambda qmax, xp: SmearedGradient(qmax, xp, dtype=np.complex128)                                      # noqa: E731
        same_result(SmearedToy, (1, 1, 1), 2, 9, [(1, 4), (2, 2)], double)                                            # 2 states on 4 processes
        same_result(SmearedToy, (1, 1, 1), 2, 9, [(1, 4), (2, 2)], tol=5e-8)      # single precision: its own error here, one process against double, is 5e-8
    print(f"rank {world.rank}: all passed", flush=True)
