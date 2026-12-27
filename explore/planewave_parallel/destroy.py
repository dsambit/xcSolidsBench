"""Do ranks that drop a NCCL communicator at different moments wait for each other? srun -n 4 ... python destroy.py (one GPU per rank, CUDA_VISIBLE_DEVICES).
Odd ranks drop theirs at once, the others only after the next exchange over another communicator, which they can finish only together with the odd ones."""
import time

import cupy as cp
from cupy.cuda import nccl

cp.zeros(1)
from mpi4py import MPI                                                           # noqa: E402

world = MPI.COMM_WORLD
make = lambda: nccl.NcclCommunicator(world.size, world.bcast(nccl.get_unique_id() if world.rank == 0 else None), world.rank)       # noqa: E731
wait, queue = cp.cuda.get_current_stream().synchronize, cp.cuda.get_current_stream().ptr
x = cp.ones(1000)
total = lambda c: (c.allReduce(x.data.ptr, x.data.ptr, x.size, nccl.NCCL_DOUBLE, nccl.NCCL_SUM, queue), wait())                    # noqa: E731
first, second = make(), make()
total(first), total(second)
if world.rank == 0:
    print("NCCL", nccl.get_version(), "cupy", cp.__version__, flush=True)
t = time.time()
if world.rank % 2:
    del first
    print(f"rank {world.rank}: dropped after {time.time() - t:.3f} s", flush=True)
total(second)
print(f"rank {world.rank}: next exchange done after {time.time() - t:.3f} s", flush=True)
