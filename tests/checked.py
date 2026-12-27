"""A communicator that finds deadlocks and hides no luck: before every exchange the ranks compare what they are about to do, and the result of every sum differs
between the ranks by a relative `noise`, as an MPI library may do in the last bits. Noise of that size hardly ever turns a decision, so the sums that
decisions are made of differ by LOUD: the residual norms of a band group and the eigenvalues. The result of the run may not depend on it, because every rank must
take these numbers from rank 0."""
import hashlib
import time

import numpy as np
from mpi4py import MPI

from xcsb.planewave import parallel

LOUD = 0.5
PATIENCE = 60.0              # seconds until a rank that does not arrive counts as lost


class Checked(parallel.Ranks):
    noise, group = 0.0, False

    def _compare(self, *what):
        """Raises where the ranks call different exchanges, or one with different sizes, or where one does not call at all."""
        mine, all_ = np.frombuffer(hashlib.blake2b(repr(what).encode(), digest_size=8).digest(), np.uint64), np.empty(self.size, np.uint64)
        request, end = self.comm.Iallgather(mine, all_), time.monotonic() + PATIENCE
        while not request.Test():
            if time.monotonic() > end:
                raise RuntimeError(f"rank {self.rank} waits in {what}: another rank is elsewhere")
            time.sleep(1e-5)
        if (all_ != mine).any():
            raise RuntimeError(f"rank {self.rank}: {what}, other ranks: something else")

    def total(self, x):
        self._compare("total", x.shape, x.dtype.str, isinstance(x, np.ndarray))
        x = super().total(x)
        decisive = x.dtype.kind == "f" and x.ndim == (2 if self.group else 3) and x.shape[-1] < 100     # (norms, kinetic energies) of the bands; (k, spin, band)
        return x * x.dtype.type(1 + self.rank * (LOUD if decisive and self.noise else self.noise)) if x.dtype.kind in "fc" else x

    def same(self, x):
        self._compare("same", x.shape, x.dtype.str, isinstance(x, np.ndarray))
        return super().same(x)

    def largest(self, x):
        self._compare("largest")
        return super().largest(x)

    def first(self, f):
        self._compare("first")
        return super().first(f)

    def agree(self, obj):
        self._compare("agree")
        return super().agree(obj)

    def deal(self, x, n):
        self._compare("deal", len(x), n, x.dtype.str)
        return super().deal(x, n)

    def collect(self, y, m):
        self._compare("collect", m, y.shape[1], y.dtype.str)
        return super().collect(y, m)

    def split(self, color):
        self._compare("split")
        part = super().split(color)
        if part.size > 1:
            part.noise, part.group = self.noise, self.noise > 0                             # a run splits its communicator into band groups
        return part


def mismatches_are_errors(comm):
    """The check itself: another exchange, or another size, on one rank raises on all."""
    odd = comm.rank == comm.size - 1
    for wrong in (lambda: comm.total(np.ones(3 + odd)), lambda: comm.largest(1.0) if odd else comm.total(np.ones(3))):
        try:
            wrong()
        except RuntimeError:
            continue
        MPI.COMM_WORLD.Abort(1)
