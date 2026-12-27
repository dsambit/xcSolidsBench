"""How long the exchanges of a distributed eigensolver take between the GPUs of a node, and what they compete with.

    srun -n 4 ... python transport.py visible|bound [mpi] [nccl]

visible: every rank sees all GPUs and takes the one of its local rank; bound: CUDA_VISIBLE_DEVICES has been set to one GPU per rank before.
Alltoallv and Allreduce of complex128 arrays, Bcast; seconds of the slowest rank, median of 20, the device's work finished before and after.
Rank 0 then times the local work of one Davidson expansion."""
import os
import sys
import time

import cupy as cp
import numpy as np

bind, kinds = sys.argv[1], sys.argv[2:] or ["mpi"]
if bind == "visible":
    cp.cuda.Device(int(os.environ["SLURM_LOCALID"])).use()
cp.zeros(1)                                                                      # the context exists before MPI_Init
from mpi4py import MPI                                                           # noqa: E402

world = MPI.COMM_WORLD
R, r = world.size, world.rank
sync = cp.cuda.get_current_stream().synchronize
bus = world.gather((r, cp.cuda.runtime.deviceGetPCIBusId(cp.cuda.runtime.getDevice()), cp.cuda.runtime.getDeviceCount()))
if r == 0:
    print(f"{bind}: {R} ranks, {MPI.Get_library_version().splitlines()[0]}", bus, flush=True)


class NCCL:
    def __init__(self):
        from cupy.cuda import nccl
        self.n = nccl
        uid = world.bcast(nccl.get_unique_id() if r == 0 else None)
        self.c, self.s = nccl.NcclCommunicator(R, uid, r), cp.cuda.get_current_stream().ptr

    def alltoall(self, a, b, m):
        self.n.groupStart()
        for p in range(R):
            self.c.send(a.data.ptr + p * m * 16, 2 * m, self.n.NCCL_DOUBLE, p, self.s)
            self.c.recv(b.data.ptr + p * m * 16, 2 * m, self.n.NCCL_DOUBLE, p, self.s)
        self.n.groupEnd()

    def allreduce(self, a, b):
        self.c.allReduce(a.data.ptr, b.data.ptr, 2 * a.size, self.n.NCCL_DOUBLE, self.n.NCCL_SUM, self.s)

    def bcast(self, a):
        self.c.broadcast(a.data.ptr, a.data.ptr, 2 * a.size, self.n.NCCL_DOUBLE, 0, self.s)


class Mpi:
    def alltoall(self, a, b, m):
        sync()
        world.Alltoallv([a, [m] * R], [b, [m] * R])

    def allreduce(self, a, b):
        sync()
        world.Allreduce(a, b)

    def bcast(self, a):
        sync()
        world.Bcast(a)


def clock(f, repeat=20):
    t = []
    for _ in range(repeat + 3):
        sync()
        world.Barrier()
        t0 = time.perf_counter()
        f()
        sync()
        t.append(world.allreduce(time.perf_counter() - t0, MPI.MAX))
    return np.median(t[3:])


for kind in kinds:
    x = dict(mpi=Mpi, nccl=NCCL)[kind]()
    for m in (1000, 10000, 100000, 1000000, 4000000):                            # numbers per pair of ranks; an allreduce of the same total size
        a = cp.random.default_rng(r).random(2 * m * R).view(complex)
        b = cp.empty_like(a)
        x.alltoall(a, b, m)
        sync()
        t = clock(lambda: x.alltoall(a, b, m)), clock(lambda: x.allreduce(a, b)), clock(lambda: x.bcast(a))
        if r == 0:
            gb = m * 16 / 1e9
            print(f"{kind:5s} {m * 16 / 1e6:8.3f} MB per pair   alltoall {1e3 * t[0]:8.3f} ms ({gb * (R - 1) / t[0]:6.1f} GB/s out)   allreduce of {gb * R * 1e3:8.3f} MB"
                  f" {1e3 * t[1]:8.3f} ms   bcast {1e3 * t[2]:8.3f} ms", flush=True)
world.Barrier()
if r == 0:
    import cupyx.scipy.fft as fft

    def alone(name, f):
        t = []
        for _ in range(8):
            sync()
            t0 = time.perf_counter()
            f()
            sync()
            t.append(time.perf_counter() - t0)
        print(f"{name:60s} {1e3 * np.median(t[2:]):9.3f} ms", flush=True)
    import scipy.linalg
    for n in (33, 66, 132, 260, 520, 1040):
        h = cp.random.default_rng(0).random((n, 2 * n)).view(complex)
        h = h + h.conj().T
        k = h.get()
        alone(f"eigh {n}, GPU", lambda: cp.linalg.eigh(h))
        if n <= 260:
            alone(f"eigh {n}, host", lambda: scipy.linalg.eigh(k, driver="evd"))
    for nb, shape in ((33, (35, 35, 270)), (64, (48, 48, 400))):
        for d in (np.complex128, np.complex64):
            f = cp.ones((nb,) + shape, d)
            alone(f"3D FFT {nb} x {shape} {d.__name__}", lambda: fft.fftn(f, axes=(1, 2, 3), overwrite_x=True))
    for nb, nq in ((33, 17367), (260, 60000)):
        for d in (np.complex128, np.complex64):
            w, v = cp.ones((nb, nq), d), cp.ones((3 * nb, nq), d)
            alone(f"projection {nb} on {3 * nb} vectors of {nq}, {d.__name__}", lambda: (w @ v.conj().T) @ v)
