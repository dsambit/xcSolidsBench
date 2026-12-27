"""Everything of the solver that depends on the device: the array module, host copies, FFTs, the clock, the exchange with JAX and with other devices, and fused loops
(scatter, gather, synthesis, analysis, density sums) written once with array operations for the host and once as a kernel for the GPU. The rest of the
package uses the array module's common functions only, so another vendor's library is put in here."""
import functools
import os
import time

import numpy as np

WORKERS = int(os.environ.get("OMP_NUM_THREADS", 1))                 # threads of a host FFT


def array_module(gpu):
    if not gpu:
        return np
    import cupy
    return cupy


def use_pool(xp):
    """All arrays from cupy's memory pool. gpu4pyscf (imported by xchole) replaces the allocator by one that takes every array above 100 MB from the
    driver: 0.1 s per array."""
    if xp is not np:
        xp.cuda.set_allocator(xp.get_default_memory_pool().malloc)


def host(x):
    return x.get() if hasattr(x, "get") else np.asarray(x)


def fft(xp, name, x, shape):
    """fftn, ifftn, rfftn or irfftn over the last len(shape) axes of x (all leading axes in one batch); shape: the real grid. A complex transform may
    overwrite x."""
    if x.size == 0:                                                  # an empty batch
        half = tuple(shape[:-1]) + (shape[-1] // 2 + 1,)
        kind = np.result_type(x.dtype, np.complex64)
        return xp.empty(x.shape[:x.ndim - len(shape)] + (half if name == "rfftn" else tuple(shape)), kind if name != "irfftn" else kind.type(0).real.dtype)
    more = dict(s=shape) if name == "irfftn" else {}
    more.update(overwrite_x=name in ("fftn", "ifftn"), axes=tuple(range(-len(shape), 0)))
    if xp is np:
        import scipy.fft
        return getattr(scipy.fft, name)(x, workers=WORKERS, **more)
    import cupyx.scipy.fft
    return getattr(cupyx.scipy.fft, name)(x, **more)


def now(xp):
    """The time with the device's work finished."""
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()
    return time.perf_counter()


def mark(xp):
    """A point in the device's queue; between(a, b): the seconds from one to the next, once the device has passed both."""
    return time.perf_counter() if xp is np else xp.cuda.get_current_stream().record()


def between(a, b):
    if isinstance(a, float):
        return b - a
    import cupy
    return 1e-3 * cupy.cuda.get_elapsed_time(a, b)


class Collective:
    """Exchanges of device arrays between the ranks of an MPI communicator, one device each, by NCCL (RCCL in cupy's build for AMD). They run in the
    device's queue: the host does not wait for them. ncclCommDestroy, which cupy calls when Python drops the object, is a collective call (NCCL's documentation):
    left to the garbage collector it comes at a different moment on every rank, a deadlock. So all communicators are kept until the process ends."""
    alive = []

    def __init__(self, comm):
        from cupy.cuda import nccl
        self.nccl, self.rank = nccl, comm.Get_rank()
        self.comm = nccl.NcclCommunicator(comm.Get_size(), comm.bcast(nccl.get_unique_id() if self.rank == 0 else None), self.rank)
        self.alive.append(self.comm)

    def _what(self, x, count=None):
        """(count, type) of real numbers."""
        double = x.dtype.char in "dD"
        return (x.size if count is None else count) * (2 if x.dtype.kind == "c" else 1), self.nccl.NCCL_DOUBLE if double else self.nccl.NCCL_FLOAT

    def _queue(self):
        import cupy
        return cupy.cuda.get_current_stream().ptr

    def sum(self, x):
        self.comm.allReduce(x.data.ptr, x.data.ptr, *self._what(x), self.nccl.NCCL_SUM, self._queue())

    def broadcast(self, x):
        self.comm.broadcast(x.data.ptr, x.data.ptr, *self._what(x), 0, self._queue())

    def exchange(self, out, send, got, back):
        """send[p] elements of out to rank p, back[p] elements of got from it, both in the order of the ranks."""
        a, b, q = out.data.ptr, got.data.ptr, self._queue()
        self.nccl.groupStart()
        for p, (n, m) in enumerate(zip(send, back)):
            if n:
                self.comm.send(a, *self._what(out, n), p, q)
            if m:
                self.comm.recv(b, *self._what(got, m), p, q)
            a, b = a + n * out.itemsize, b + m * got.itemsize
        self.nccl.groupEnd()


def release(xp):
    """Gives the unused memory back to the device (between two systems)."""
    if xp is not np:
        xp.fft.config.get_plan_cache().clear()
        xp.get_default_memory_pool().free_all_blocks()


def memory_gb(xp):
    return None if xp is np else xp.get_default_memory_pool().total_bytes() / 1e9


def to_jax(xp, x):
    if xp is np:
        return x
    import jax.numpy as jnp
    return jnp.from_dlpack(xp.ascontiguousarray(x))


def from_jax(xp, x):
    return np.asarray(x) if xp is np else xp.from_dlpack(x)


# -- fused loops. Sizes: M terms, B bands, K planes and X points along the first axis, L points of the other two axes, Q plane waves
SOURCE = r"""
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif
typedef COMPLEX Z;                       // the coefficients and the orbitals: float2 or double2
typedef REAL R;                          // the smeared fields: float or double
struct C { R x, y; };

#ifdef SCATTER
// F[m][b][index[q]] = v[m][q] c[b][q]
extern "C" __global__ void run(const Z* c, const double* v, const int* index, C* F, int Q, int B, long long KL) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y, m = blockIdx.z;
    if (q >= Q) return;
    const double w = v[(long long)m * Q + q];
    const Z z = c[(long long)b * Q + q];
    F[(m * (long long)B + b) * KL + index[q]] = C{R(w * z.x), R(w * z.y)};
}
#endif
#ifdef GATHER
// c[b][q] = sum_m v[m][q] F[m][b][index[q]]
extern "C" __global__ void run(const C* F, const double* v, const int* index, Z* c, int Q, int B, int M, long long KL) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (q >= Q) return;
    double x = 0, y = 0;
    for (int m = 0; m < M; m++) {
        const double w = v[(long long)m * Q + q];
        const C z = F[(m * (long long)B + b) * KL + index[q]];
        x += w * z.x; y += w * z.y;
    }
    Z z;
    z.x = x; z.y = y;
    c[(long long)b * Q + q] = z;
}
#endif
#ifdef SYNTHESIS
// g_s[b][x][l] = sum_k E[x][k] sum_m u_s[m][x][l] F[m][b][k][l], s = 0..S-1; a block takes P neighbouring lines, F staged in shared memory
extern "C" __global__ void run(const C* F, const R* u0, const R* u1, const C* E, C* g0, C* g1, int B, int L) {
    __shared__ C f[P][K][M];
    const int b = blockIdx.y, l0 = blockIdx.x * P, t = threadIdx.x;
    for (int i = t; i < P * K * M; i += X * P) {
        const int m = i / (P * K), k = (i / P) % K, p = i % P;
        if (l0 + p < L) f[p][k][m] = F[((m * (long long)B + b) * K + k) * L + l0 + p];
    }
    __syncthreads();
    const int p = t % P, x = t / P, l = l0 + p;
    if (l >= L) return;
    R u[S][M];
    for (int m = 0; m < M; m++) {
        u[0][m] = u0[((long long)m * X + x) * L + l];
#if S == 2
        u[1][m] = u1[((long long)m * X + x) * L + l];
#endif
    }
    C g[S];
    for (int s = 0; s < S; s++) g[s] = C{0, 0};
    for (int k = 0; k < K; k++) {
        const C e = E[x * K + k];
        R re[S] = {0}, im[S] = {0};
        for (int m = 0; m < M; m++) {
            const C z = f[p][k][m];
            for (int s = 0; s < S; s++) { re[s] += u[s][m] * z.x; im[s] += u[s][m] * z.y; }
        }
        for (int s = 0; s < S; s++) { g[s].x += e.x * re[s] - e.y * im[s]; g[s].y += e.x * im[s] + e.y * re[s]; }
    }
    const long long o = ((long long)b * X + x) * L + l;
    g0[o] = g[0];
#if S == 2
    g1[o] = g[1];
#endif
}
#endif
#ifdef ANALYSIS
// F[m][b][k][l] = sum_x conj(E[x][k]) u[m][x][l] f[b][x][l], the transpose of the synthesis
extern "C" __global__ void run(const C* f, const R* u, const C* E, C* F, int B, int L) {
    __shared__ R us[P][M][X];
    __shared__ C fs[P][X];
    const int b = blockIdx.y, l0 = blockIdx.x * P, t = threadIdx.x;
    for (int i = t; i < P * M * X; i += K * P) {
        const int m = i / (P * X), x = (i / P) % X, p = i % P;
        if (l0 + p < L) us[p][m][x] = u[((long long)m * X + x) * L + l0 + p];
    }
    for (int i = t; i < P * X; i += K * P) {
        const int x = i / P, p = i % P;
        if (l0 + p < L) fs[p][x] = f[((long long)b * X + x) * L + l0 + p];
    }
    __syncthreads();
    const int p = t % P, k = t / P, l = l0 + p;
    if (l >= L) return;
    C a[X];
    for (int x = 0; x < X; x++) { const C e = E[x * K + k]; a[x] = C{e.x * fs[p][x].x + e.y * fs[p][x].y, e.x * fs[p][x].y - e.y * fs[p][x].x}; }
    for (int m = 0; m < M; m++) {
        R re = 0, im = 0;
        for (int x = 0; x < X; x++) { re += us[p][m][x] * a[x].x; im += us[p][m][x] * a[x].y; }
        F[((m * (long long)B + b) * K + k) * L + l] = C{re, im};
    }
}
#endif
#ifdef SUMS
// p += 2 w Re psi* g, t += w |g|^2/2, and their derivatives with g1 = dg/da
extern "C" __global__ void run(const Z* psi, const C* g, const C* g1, const double* w, double* p, double* t, double* dp, double* dt, int B, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double a = 0, c = 0, a1 = 0, c1 = 0;
    for (int b = 0; b < B; b++) {
        const long long o = (long long)b * n + i;
        const Z s = psi[o], x = {g[o].x, g[o].y}, y = {g1[o].x, g1[o].y};
        a += 2 * w[b] * (s.x * x.x + s.y * x.y);   c += 0.5 * w[b] * (x.x * x.x + x.y * x.y);
        a1 += 2 * w[b] * (s.x * y.x + s.y * y.y);  c1 += w[b] * (x.x * y.x + x.y * y.y);
    }
    p[i] += a; t[i] += c; dp[i] += a1; dt[i] += c1;
}
#endif
#ifdef FLUX
// loc += vp g, f = vp psi + vt g/2
extern "C" __global__ void run(const Z* psi, const C* g, const double* vp, const double* vt, Z* loc, C* f, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (i >= n) return;
    const long long o = (long long)b * n + i;
    const Z s = psi[o], x = {g[o].x, g[o].y};
    const double v = vp[i], h = 0.5 * vt[i];
    loc[o].x += v * x.x; loc[o].y += v * x.y;
    f[o] = C{R(v * s.x + h * x.x), R(v * s.y + h * x.y)};
}
#endif
"""


@functools.lru_cache(maxsize=None)
def _kernel(name, dtype, orbitals=np.complex128, **sizes):
    import cupy
    sizes["REAL"] = "float" if dtype == np.complex64 else "double"
    sizes["COMPLEX"] = "float2" if orbitals == np.complex64 else "double2"
    return cupy.RawKernel(SOURCE, "run", options=("-std=c++17", f"-D{name}") + tuple(f"-D{k}={v}" for k, v in sizes.items()))


def _lines(K, X, per_line):
    """Lines per block: four neighbours (one 64-byte read) as far as 40 kB of shared memory and 1024 threads allow."""
    return max(1, min(4, 40000 // per_line, 1024 // max(K, X)))


def scatter(xp, c, v, index, KL, dtype):
    """(M, B, KL) of the complex type dtype: v[m] c[b] at index, 0 elsewhere."""
    M, (B, Q) = len(v), c.shape
    F = xp.zeros((M, B, KL), dtype)
    if xp is np:
        F[..., index] = v[:, None] * c[None]
    else:
        _kernel("SCATTER", dtype, c.dtype)(((Q + 255) // 256, B, M), (256, 1, 1), (c, v, index, F, np.int32(Q), np.int32(B), np.int64(KL)))
    return F


def gather(xp, F, v, index, dtype):
    """(B, Q) of the complex type dtype: sum_m v[m] F[m] at index."""
    M, B, KL = F.shape
    if xp is np:
        return (v[:, None] * F[..., index]).sum(0).astype(dtype)
    Q = len(index)
    c = xp.empty((B, Q), dtype)
    _kernel("GATHER", F.dtype, dtype)(((Q + 255) // 256, B), (256, 1), (F, v, index, c, np.int32(Q), np.int32(B), np.int32(M), np.int64(KL)))
    return c


def synthesis(xp, F, us, E, planes):
    """[sum_m u_m(r) sum_k E(x, k) F_m(k, l)] for each factor set u of us (one or two), F (M, B, K, L), u (M, X L), E = exp(2 pi i x planes/X)."""
    (M, B, K, L), X = F.shape, len(E)
    if xp is np:
        f = np.zeros((M, B, X, L), F.dtype)
        f[:, :, planes] = F
        import scipy.fft
        f = scipy.fft.ifft(f, axis=2, workers=WORKERS, overwrite_x=True, norm="forward").reshape(M, B, X * L)
        return [np.einsum("mr,mbr->br", u, f) for u in us]
    P = _lines(K, X, F.itemsize * M * K)
    g = [xp.empty((B, X * L), F.dtype) for _ in us]
    _kernel("SYNTHESIS", F.dtype, M=M, K=K, X=X, P=P, S=len(us))(((L + P - 1) // P, B), (X * P, 1), (F, us[0], us[-1], E, g[0], g[-1], np.int32(B), np.int32(L)))
    return g


def analysis(xp, f, u, E, planes):
    """sum_x conj(E(x, k)) u_m(r) f(r), the transpose of the synthesis: f (B, X L) -> (M, B, K, L)."""
    (X, K), M, B = E.shape, len(u), len(f)
    L = f.shape[1] // X
    if xp is np:
        import scipy.fft
        return scipy.fft.fft((u[:, None] * f[None]).reshape(M, B, X, L), axis=2, workers=WORKERS, overwrite_x=True)[:, :, planes]
    P = _lines(K, X, f.itemsize // 2 * X * (M + 2))
    F = xp.empty((M, B, K, L), f.dtype)
    _kernel("ANALYSIS", f.dtype, M=M, K=K, X=X, P=P)(((L + P - 1) // P, B), (K * P, 1), (f, u, E, F, np.int32(B), np.int32(L)))
    return F


def density_sums(xp, psi, g, g1, w, p, t, dp, dt):
    """Adds sum_b 2 w Re psi* g to p, sum_b w |g|^2/2 to t, and the derivatives with g1 = dg/da to dp, dt."""
    B, n = psi.shape
    if xp is np:
        w = w[:, None]
        p += 2 * (w * (psi.conj() * g).real).sum(0)
        t += 0.5 * (w * np.abs(g) ** 2).sum(0)
        dp += 2 * (w * (psi.conj() * g1).real).sum(0)
        dt += (w * (g.conj() * g1).real).sum(0)
    else:
        _kernel("SUMS", g.dtype)(((n + 255) // 256,), (256,), (psi, g, g1, w, p, t, dp, dt, np.int32(B), np.int32(n)))


def flux(xp, psi, g, vp, vt, loc):
    """Adds vp g to loc; returns vp psi + vt g/2."""
    if xp is np:
        loc += (vp * g).astype(loc.dtype)
        return (vp * psi + 0.5 * vt * g).astype(g.dtype)
    B, n = psi.shape
    f = xp.empty_like(g)
    _kernel("FLUX", g.dtype, psi.dtype)(((n + 255) // 256, B), (256, 1), (psi, g, vp, vt, loc, f, np.int32(n)))
    return f
