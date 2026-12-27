"""The processes of one calculation, one per device. `One` is a single process, `Ranks` an MPI communicator; both have the same methods, so the solver is
written once and contains no case distinction. Every method is called by all ranks.

No deadlocks (user): a choice that decides which exchanges follow, or their sizes, is made on one rank and sent to all. That holds for every threshold on a computed
number, because rounding can make ranks choose differently: the same formula on two processes, and even the result of total, need not agree to the last bit.
Compare only integers, inputs, and numbers that came from first, same or agree. An error on one rank must end all of them: it is never caught around an
exchange without abort. tests/parallel_cases.py checks the order and the sizes of all exchanges, with sums that differ between the ranks.

    total(x)         the sum over the ranks (x may be overwritten)
    largest(x)       the largest of one number per rank
    first(f)         f() computed on rank 0 and sent to all: what must be the same everywhere to the last bit (decisions, eigenvectors); an error in f is
                     raised on all ranks
    same(x)          the array x of rank 0, where every rank has one of this shape
    agree(obj)       obj with its attributes that are numbers or host arrays replaced by those of rank 0
    deal(x, n)       (vectors, own part of n) -> (own vectors, n)
    collect(y, m)    (own vectors, n) -> (all m vectors, own part of n), its inverse
    part(n), own     the own part of n contiguous elements; the own vectors, dealt in turn: slice(rank, None, size)
    split(color)     the communicator of the ranks with the same color; the same colors give the same object again
    abort()          ends all ranks (One: returns, the caller goes on)
    spent()          (seconds, bytes sent) in exchanges since the last call, waiting for the other ranks included

Host arrays travel by MPI, device arrays by the device's own library (device.Collective): a sum over four GPUs of one node takes 0.05 ms for 0.6 MB and 0.5 ms
for 64 MB, 0.7 and 43 ms with device-aware MPI (explore/planewave_parallel/transport.py)."""
from __future__ import annotations

import sys

import numpy as np

from . import device


class One:
    rank, size, own = 0, 1, slice(0, None, 1)

    def total(self, x):
        return x

    largest = same = agree = deal = collect = lambda self, x, *_: x

    def first(self, f):
        return f()

    def part(self, n):
        return slice(0, n)

    def split(self, color):
        return self

    def abort(self):
        pass

    def spent(self):
        return 0.0, 0


class HostCollective:
    """device.Collective for host arrays."""

    def __init__(self, comm):
        self.comm = comm

    def sum(self, x):
        from mpi4py import MPI
        self.comm.Allreduce(MPI.IN_PLACE, x)

    def broadcast(self, x):
        self.comm.Bcast(x)

    def exchange(self, out, send, got, back):
        self.comm.Alltoallv([out, send], [got, back])


class Ranks:
    def __init__(self, comm, xp):
        self.comm, self.xp, self.rank, self.size = comm, xp, comm.Get_rank(), comm.Get_size()
        self.own, self.marks, self.bytes, self.parts = slice(self.rank, None, self.size), [], 0, {}
        self.host = HostCollective(comm)
        self.device = self.host if xp is np else device.Collective(comm)

    def _run(self, x, call, sent):
        """One exchange of arrays like x; the marks lie in the device's queue, the host does not wait."""
        xp, by = (np, self.host) if isinstance(x, np.ndarray) else (self.xp, self.device)
        t = device.mark(xp)
        call(by)
        self.marks.append((t, device.mark(xp)))
        self.bytes += sent

    def spent(self):
        device.now(self.xp)
        out = sum(device.between(a, b) for a, b in self.marks), self.bytes
        self.marks, self.bytes = [], 0
        return out

    def _module(self, x):
        return np if isinstance(x, np.ndarray) else self.xp

    def total(self, x):
        x = self._module(x).ascontiguousarray(x)
        if x.size:
            self._run(x, lambda by: by.sum(x), x.nbytes)
        return x

    def same(self, x):
        x = self._module(x).ascontiguousarray(x)
        if x.size:
            self._run(x, lambda by: by.broadcast(x), x.nbytes if self.rank == 0 else 0)
        return x

    def agree(self, obj):
        vars(obj).update(self.comm.bcast({k: v for k, v in vars(obj).items() if isinstance(v, (int, float, np.ndarray))}))
        return obj

    def largest(self, x):
        return max(self.comm.allgather(x))

    def first(self, f):
        """f returns an array, a number or another host object, or a tuple of them."""
        x, head = None, None
        array = lambda y: getattr(y, "ndim", 0) > 0                                                                # noqa: E731
        if self.rank == 0:
            try:
                x = f()
            except Exception as error:
                self.comm.bcast((None, repr(error)))
                raise
            single = not isinstance(x, tuple)
            x = [self._module(y).ascontiguousarray(y) if array(y) else y for y in ((x,) if single else x)]
            head = single, [(True, (self._module(y) is np, y.shape, y.dtype.str)) if array(y) else (False, y) for y in x]
        single, head = self.comm.bcast(head)
        if single is None:
            raise RuntimeError(f"on rank 0: {head}")
        if self.rank:
            x = [(np if y[0] else self.xp).empty(y[1], y[2]) if is_array else y for is_array, y in head]
        x = [self.same(y) if is_array else y for (is_array, _), y in zip(head, x)]
        return x[0] if single else tuple(x)

    def _edges(self, n):
        """Where the parts of n elements begin: at multiples of 16, since libraries that take a part of an array without copying it (JAX) want its address aligned."""
        blocks = -(-n // 16)
        return [min(n, 16 * (blocks * r // self.size)) for r in range(self.size + 1)]

    def part(self, n):
        e = self._edges(n)
        return slice(e[self.rank], e[self.rank + 1])

    def _order(self, m):
        """The vectors sorted by their owner, and how many each rank owns."""
        lists = [np.arange(r, m, self.size) for r in range(self.size)]
        return np.concatenate(lists), [len(x) for x in lists]

    def _exchange(self, xp, out, send, back):
        """All to all of flat arrays; send, back: the numbers per rank."""
        got = xp.empty(sum(back), out.dtype)
        self._run(out, lambda by: by.exchange(out, send, got, back), out.nbytes - send[self.rank] * out.itemsize)
        return got

    def deal(self, x, n):
        xp, (order, count), e = self._module(x), self._order(len(x)), self._edges(n)
        mine, w = count[self.rank], x.shape[1]
        back = [mine * (b - a) for a, b in zip(e, e[1:])]
        got, y, i = self._exchange(xp, x[xp.asarray(order)].reshape(-1), [c * w for c in count], back), xp.empty((mine, n), x.dtype), 0
        for a, b, c in zip(e, e[1:], back):
            y[:, a:b] = got[i:i + c].reshape(mine, b - a)
            i += c
        return y

    def collect(self, y, m):
        xp, (order, count), e = self._module(y), self._order(m), self._edges(y.shape[1])
        w = e[self.rank + 1] - e[self.rank]
        out = xp.concatenate([y[:, a:b].reshape(-1) for a, b in zip(e, e[1:])])
        got = self._exchange(xp, out, [len(y) * (b - a) for a, b in zip(e, e[1:])], [c * w for c in count])
        return got.reshape(m, w)[xp.asarray(np.argsort(order))]

    def split(self, color):
        colors = tuple(self.comm.allgather(color))
        if colors not in self.parts:                                                    # made once: communicators are never destroyed, see device.Collective
            comm = self.comm.Split(color, self.rank)
            self.parts[colors] = type(self)(comm, self.xp) if comm.Get_size() > 1 else One()
        return self.parts[colors]

    def abort(self):
        self.comm.Abort(1)


def world(xp):
    """All processes of the MPI launch, one device each: every process sees its own device only (CUDA_VISIBLE_DEVICES, set by the launcher), so that every
    library of the process takes the same one. An error that nobody catches ends all processes."""
    from mpi4py import MPI
    show = sys.excepthook

    def stop(*error):
        show(*error)
        sys.stderr.flush()
        MPI.COMM_WORLD.Abort(1)
    sys.excepthook = stop
    return Ranks(MPI.COMM_WORLD, xp)


BAND_EFFICIENCY = 0.75


def process_grid(size, states):
    """(groups, ranks per group) for a number of (k, spin) states: every group works on its own states, the ranks of a group share the bands of each. Among
    the ways to write size = groups x ranks the one with the shortest estimated step, ceil(states/groups) states one after the other, each
    shared by b ranks at BAND_EFFICIENCY per doubling of b."""
    def cost(groups):
        b = size // groups
        return -(-states // groups) / b * BAND_EFFICIENCY ** -np.log2(b), b
    groups = min((g for g in range(1, min(size, states) + 1) if size % g == 0), key=cost)
    return groups, size // groups


def share(costs, groups):
    """The items of each group, the most expensive ones first, each to the group with the least work so far."""
    out, load = [[] for _ in range(groups)], np.zeros(groups)
    for i in np.argsort(-np.asarray(costs, float), kind="stable"):
        g = int(np.argmin(load))
        out[g].append(int(i))
        load[g] += costs[i]
    return [sorted(x) for x in out]
