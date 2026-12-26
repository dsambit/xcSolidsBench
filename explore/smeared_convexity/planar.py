"""Second variation of int e(rho, rho', L) for planar densities rho(z), with the smeared Laplacian whose width depends on rho and grad rho.
    python planar.py OUT.json
For a planar density the x', y' integrals are done analytically: the kernel is K(d, A) = g'' of the one-dimensional Gaussian of exponent
A = a(z) + a(z'). Everything is a double sum over a fine periodic grid (spectral accuracy). Checks: the operator formula of the note against
automatic differentiation; the limit of short waves; the response of the uniform gas."""
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
C, XC, Q, NU = 1.5, 100.0, 1e-7, 0.1
PER = 8.0                                                                     # period (bohr)


def a_of(r, w, c=C):
    n = r + Q
    y = ((6 * jnp.pi ** 2 * n) ** (2 / 3) + NU * w ** 2 / n ** 2) / XC
    return 0.5 * c * XC * (1 - jnp.exp(-(y + y ** 2 / 2 + y ** 3 / 3)))


def e_of(r, w, L):
    """Test integrand: LDA exchange of one spin times F(q, p), with coupling of all three variables."""
    kf2 = (6 * jnp.pi ** 2 * r) ** (2 / 3)
    q, p = L / (4 * kf2 * r), w ** 2 / (4 * kf2 * r ** 2)
    F = 1 + (0.4 * q ** 2 + 0.3 * q) / (1 + q ** 2) + 0.2 * p / (1 + p) + 0.1 * q * p / (1 + q ** 2 + p ** 2)
    return -0.75 * (6 / jnp.pi) ** (1 / 3) * r ** (4 / 3) * F


def grid(n):
    z = np.arange(n) * PER / n
    k = 2 * np.pi / PER * np.fft.fftfreq(n, 1 / n)
    k[n // 2] = 0
    d = z[:, None] - z[None]
    d = d - PER * np.round(d / PER)
    img = [jnp.asarray(d + m * PER) for m in (-1, 0, 1)]
    dz = lambda f: jnp.fft.ifft(1j * k * jnp.fft.fft(f)).real
    return z, PER / n, img, dz


def kern(d, A):
    return jnp.sqrt(A / jnp.pi) * (4 * A ** 2 * d ** 2 - 2 * A) * jnp.exp(-A * d ** 2)


def dA(f):
    """d/dA of an elementwise kernel."""
    return lambda d, A: jax.jvp(lambda x: f(d, x), (A,), (jnp.ones_like(A),))[1]


def matrices(img, a, h):
    A = a[:, None] + a[None]
    K1 = dA(kern); K2 = dA(K1)
    return tuple(h * sum(f(d, A) for d in img) for f in (kern, K1, K2))


def lap(rho, w, img, h):
    a = a_of(rho, w)
    return h * sum(kern(d, a[:, None] + a[None]) for d in img) @ rho


def second(rho, fs, g):
    """1/2 d2/dt2 E[rho + t f]: total, and its split, from the operator formula; the local short-wave coefficient."""
    z, h, img, dz = g
    w = dz(rho)
    a = a_of(rho, w)
    ar, aw = (jax.vmap(jax.grad(a_of, i))(rho, w) for i in (0, 1))
    H = jax.vmap(jax.hessian(a_of, (0, 1)))(rho, w)
    K, K1, K2 = matrices(img, a, h)
    L = K @ rho
    eL = jax.vmap(jax.grad(e_of, 2))(rho, w, L)
    He = jax.vmap(jax.hessian(e_of, (0, 1, 2)))(rho, w, L)
    D, D2 = K1 @ rho, K2 @ rho
    P = eL * D + rho * (K1 @ eL)
    P2 = eL * D2 + rho * (K2 @ eL)
    Hww = He[1][1] + 2 * D * aw * He[1][2] + (He[2][2] * D ** 2 + P2) * aw ** 2 + P * H[1][1]       # the effective curvature of the note
    out = []
    for f in fs:
        df = dz(f)
        da = ar * f + aw * df
        l = K @ f + D * da + K1 @ (rho * da)
        v = (f, df, l)
        q = 0.5 * sum(v[i] * He[i][j] * v[j] for i in range(3) for j in range(3))
        al2 = 0.5 * (H[0][0] * f ** 2 + 2 * H[0][1] * f * df + H[1][1] * df ** 2)
        s = eL * da * (K1 @ f) + da * f * (K1 @ eL) + 0.5 * P2 * da ** 2 + eL * da * (K2 @ (rho * da)) + P * al2
        out.append((h * float(jnp.sum(q + s)), h * float(jnp.sum(0.5 * Hww * df ** 2)), h * float(jnp.sum(0.5 * He[1][1] * df ** 2))))
    return out, L


def main():
    res = {}
    dens = lambda z: 0.06 * (1.02 + 0.75 * np.cos(2 * np.pi * z / PER) + 0.2 * np.cos(4 * np.pi * z / PER + 0.4))
    # 1: operator formula against automatic differentiation
    g = grid(256); z, h, img, dz = g
    rho = jnp.asarray(dens(z))
    E = lambda r: h * jnp.sum(e_of(r, dz(r), lap(r, dz(r), img, h)))
    dev = []
    for k, ph in ((1, 0.3), (3, 1.0), (9, 0.0), (25, 0.7)):
        f = jnp.sqrt(rho) * jnp.cos(2 * jnp.pi * k * z / PER + ph)
        ad = 0.5 * jax.jvp(lambda r: jax.jvp(E, (r,), (f,))[1], (rho,), (f,))[1]
        ours = second(rho, [f], g)[0][0][0]
        dev.append(abs(float(ad) - ours) / abs(float(ad)))
    res["formula_vs_ad"] = max(dev)
    # 2: short waves, u = phi0 cos(k z): kinetic energy of the change 1/2 int |u'|^2
    n = 2048; g = grid(n); z, h, img, dz = g
    rho = jnp.asarray(dens(z)); w = dz(rho)
    res["density_range"] = [float(rho.min()), float(rho.max())]
    lim, _ = second(rho, [], g)
    Hl = jax.vmap(jax.hessian(e_of, (0, 1, 2)))(rho, w, dz(dz(rho)))
    rows = []
    ks = (4, 8, 16, 32, 64, 128, 256)
    fs = [2 * jnp.sqrt(rho) * jnp.cos(2 * jnp.pi * m * z / PER) * jnp.sqrt(rho) for m in ks]          # f = 2 phi u, phi^2 = rho, u = phi cos kz
    for m, f, s in zip(ks, fs, second(rho, fs, g)[0]):
        kin = h * float(jnp.sum(0.5 * dz(jnp.sqrt(rho) * jnp.cos(2 * jnp.pi * m * z / PER)) ** 2))
        df, d2 = dz(f), dz(dz(f)); v = (f, df, d2)
        pt = h * float(jnp.sum(0.5 * sum(v[i] * Hl[i][j] * v[j] for i in range(3) for j in range(3))))
        rows.append({"k": 2 * np.pi * m / PER, "smeared": s[0] / kin, "local_limit": s[1] / kin, "gradient_only": s[2] / kin, "point": pt / kin})
        print({a: round(b, 5) for a, b in rows[-1].items()})
    res["short_waves"] = rows
    # 3: uniform gas, linear response and Pi_L
    n = 512; g = grid(n); z, h, img, dz = g
    gas = []
    for m, r0 in ((4, 0.03), (8, 0.03), (12, 0.1)):
        k = 2 * np.pi * m / PER; rho = jnp.full(n, r0); f = jnp.cos(k * z) * 1.0
        F = lambda r: lap(r, dz(r), img, h)
        d1 = float(jax.jvp(F, (rho,), (f,))[1][0]) / -k ** 2
        d2 = 0.5 * jax.jvp(lambda r: jax.jvp(F, (r,), (f,))[1], (rho,), (f,))[1]
        n0 = r0 + Q; kf2 = (6 * np.pi ** 2 * n0) ** (2 / 3); Au = C * kf2; y = k * k / 4 / Au; sg = r0 / n0 / 3; Ap = 2 * Au / 3 / n0
        N = (1 + sg * y) * np.exp(-y); Pi = -2 * y * y * np.exp(-y) * Ap * (1 + sg * (y - 2))
        gas.append({"k": k, "rho": r0, "N": d1, "N_formula": N, "Pi": 2 * float(jnp.mean(d2)), "Pi_formula": Pi})
        print(gas[-1])
    res["gas"] = gas
    print("formula vs AD", res["formula_vs_ad"], dev)
    json.dump(res, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
