"""Spherical densities: nuclei, exponential tails, share of the core in the smeared Laplacian, and the short-wave condition for the capped BR
hole with the smeared Laplacian.    python atoms.py OUT.json        (radial quadrature, angles done analytically)"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np
from pyscf import dft, gto, scf

from planar import NU, Q, a_of
from xcsb.functional.becke_roussel import C_E, C_U, SHARPNESS, X_CAP, solve_x

jax.config.update("jax_enable_x64", True)
C = 1.5
TINY = 1e-300


def radial_grid(n=900, a=1e-4, b=22.0):
    x, wx = np.polynomial.legendre.leggauss(n)
    lo, hi = np.log(a), np.log(b)
    r = np.exp(lo + 0.5 * (x + 1) * (hi - lo))
    return r, 0.5 * (hi - lo) * wx * r


def width(rho, w, sat=True, floor=Q, c=C):
    """a = (c/2) h(kappa^2)."""
    k2 = (6 * np.pi ** 2 * (rho + floor)) ** (2 / 3) + NU * w ** 2 / (rho + floor) ** 2
    y = k2 / 100
    return 0.5 * c * (100 * (1 - np.exp(-(y + y * y / 2 + y ** 3 / 3))) if sat else k2)


def shell(A, r, wq):
    """int over the angles of r' of lap g_A(r - r'), times r'^2 dr'; A has shape (field, source)."""
    R, S = r[:, None], r[None]
    g = (A / np.pi) ** 1.5
    m = jnp.exp(-A * (R - S) ** 2) * -jnp.expm1(-4 * A * R * S)
    p = jnp.exp(-A * (R + S) ** 2)
    pre = np.pi / (A * R * S) * wq[None] * S ** 2
    m0 = jnp.exp(-A * (R - S) ** 2)
    d2 = m0 * ((R - S) ** 2 + 1 / A) - p * ((R + S) ** 2 + 1 / A)
    return g * pre * (4 * A ** 2 * d2 - 6 * A * m)


def dA(f, A):
    return jax.jvp(f, (A,), (jnp.ones_like(A),))[1]


def smear(a, r, wq, src, one_point=False):
    A = 2 * a[:, None] + 0 * a[None] if one_point else a[:, None] + a[None]
    return np.asarray(shell(jnp.asarray(A), r, wq) @ src)


def br(rho, g2, tau, L):
    """Capped BR energy density of one spin (JAX; the root from the converged numpy solution and three Newton steps)."""
    q = (L - 4 * (tau - g2 / (8 * rho))) / 6
    u = q / (C_U * rho ** (5 / 3))
    x = jax.lax.stop_gradient(jax.pure_callback(lambda v: np.asarray(solve_x(np.atleast_1d(np.asarray(v)))).reshape(np.shape(v)), jax.ShapeDtypeStruct(u.shape, u.dtype), jax.lax.stop_gradient(u), vmap_method="legacy_vectorized"))
    for _ in range(3):
        f = (x - 2) / x - u * jnp.exp(-2 * x / 3)
        x = x - f / (2 / x ** 2 + 2 / 3 * u * jnp.exp(-2 * x / 3))
    xc = X_CAP - jnp.logaddexp(0.0, SHARPNESS * (X_CAP - x)) / SHARPNESS
    G = (jnp.exp(xc / 3) - jnp.exp(-2 * xc / 3)) / xc - 0.5 * jnp.exp(-2 * xc / 3)
    return C_E * rho ** (4 / 3) * G


def short_wave(rho, w, tau, grad2_r, r, wq):
    """Smallest eigenvalue of the short-wave matrix (kinetic share included) for waves along and across the radius, with the gradient terms of
    the width and without them, for the capped BR hole with L smeared; also the point Laplacian's e_LL."""
    J = lambda *a: jnp.asarray(a)
    a = width(rho, w)
    A = jnp.asarray(a[:, None] + a[None])
    f = lambda B: shell(B, r, wq)
    K, K1 = f(A), dA(f, A)
    K2 = dA(lambda B: dA(f, B), A)
    L = np.asarray(K @ rho)
    E = lambda v: br(v[0], v[1] ** 2 + v[2] ** 2, v[3], v[4])                 # v = rho, w_r, w_t, tau, L
    v = jnp.stack(J(rho, w, 0 * rho, tau, L), 1)
    g1 = np.asarray(jax.vmap(jax.grad(E))(v)); H = np.asarray(jax.vmap(jax.hessian(E))(v))
    aw = np.asarray(jax.vmap(jax.grad(a_of, 1))(jnp.asarray(rho), jnp.asarray(w)))
    a_rr = np.asarray(jax.vmap(jax.grad(jax.grad(a_of, 1), 1))(jnp.asarray(rho), jnp.asarray(w)))
    a_tt = aw / w                                                             # a depends on |w|: second derivative across w
    eL = g1[:, 4]
    D, D2 = np.asarray(K1 @ rho), np.asarray(K2 @ rho)
    # the kernels are symmetric: 4 pi r^2 weights are carried by the source, so the same matrices apply to e_L
    P = eL * D + rho * np.asarray(K1 @ eL); P2 = eL * D2 + rho * np.asarray(K2 @ eL)
    out = {"L": L, "e_L": eL}
    for name, j, app, cross, G22 in (("radial", 1, a_rr, 1.0, grad2_r), ("tangential", 2, a_tt, 0.0, (2 * tau - grad2_r) / 2)):
        G = np.zeros((len(r), 2, 2)); G[:, 0, 0] = rho; G[:, 0, 1] = G[:, 1, 0] = 0.5 * w * cross; G[:, 1, 1] = np.maximum(G22, 0)
        for tag, on in (("full", 1.0), ("fixed_width", 0.0)):
            hww = H[:, j, j] + on * (cross * (2 * D * aw * H[:, j, 4] + (H[:, 4, 4] * D ** 2 + P2) * aw ** 2) + P * app)
            hwt = H[:, j, 3] + on * cross * D * aw * H[:, 4, 3]
            M = np.zeros_like(G); M[:, 0, 0] = 4 * hww; M[:, 0, 1] = M[:, 1, 0] = 2 * hwt; M[:, 1, 1] = H[:, 3, 3]
            lam = np.linalg.eigvals(G @ M).real                                # = eigenvalues of G^1/2 M G^1/2
            out[f"{name}_{tag}"] = 1 + g1[:, 3] + np.minimum(lam.min(1), 0)
    out["e_LL"] = H[:, 4, 4]
    out["m_tau"] = 1 + g1[:, 3]
    return out


def cut(d, w, tau, g2, r, wq):
    """The short-wave condition where the density is above 1e-12 (further out the ratios underflow)."""
    k = d > 1e-12
    return r[k], wq[k], d[k], short_wave(d[k], w[k], tau[k], g2[k], r[k], wq[k])


def uhf(atom, spin, basis="unc-aug-cc-pvtz"):
    m = gto.M(atom=atom, spin=spin, basis=basis, verbose=0)
    mf = (scf.RHF(m) if spin == 0 else scf.UHF(m)).run()
    c, o = (mf.mo_coeff, mf.mo_occ) if spin else ((mf.mo_coeff,) * 2, (mf.mo_occ / 2,) * 2)
    return m, c, o


def on_axis(m, c, o, r):
    """rho, d rho/dr, lap rho, tau and sum |d phi/dr|^2 per occupied orbital, on the z axis."""
    ao = dft.numint.eval_ao(m, np.stack([0 * r, 0 * r, r], 1), deriv=2)
    p = np.einsum("dgm,mi->dgi", ao, c[:, o > 0])
    rho = p[0] ** 2
    return rho, 2 * p[0] * p[3], 2 * (p[1] ** 2 + p[2] ** 2 + p[3] ** 2) + 2 * p[0] * (p[4] + p[7] + p[9]), 0.5 * (p[1] ** 2 + p[2] ** 2 + p[3] ** 2), p[3] ** 2


if __name__ == "__main__":
    out = {}
    r, wq = radial_grid()
    # nuclei: q = L / (4 k_F^2 rho) at the nucleus of a 1s density
    rows = []
    for Z in (1, 2, 3, 4, 6, 8, 10, 20, 30):
        rr, ww = r / Z, wq / Z
        d = Z ** 3 / np.pi * np.exp(-2 * Z * rr)
        row = {"Z": Z}
        for tag, sat in (("without", False), ("with", True)):
            L = smear(width(d, 2 * Z * d, sat), rr, ww, d)
            row[tag] = float(L[0] / (4 * (6 * np.pi ** 2 * d[0]) ** (2 / 3) * d[0]))
        rows.append(row); print(row)
    out["nuclei"] = rows
    # exponential tails
    rows = []
    for lam in (0.5, 0.71, 1.0, 1.34):
        d = np.exp(-2 * lam * r) * lam ** 3 / np.pi
        lap = (4 * lam ** 2 - 4 * lam / r) * d
        for fl in (0.0, Q):
            L = smear(width(d, 2 * lam * d, True, fl + TINY), r, wq, d)
            rows.append({"lam": lam, "floor": fl, "ratio": {str(x): float(np.interp(x, r, L / lap)) for x in (4, 6, 8, 12, 16)}, "rho": {str(x): float(np.interp(x, r, d)) for x in (4, 6, 8, 12, 16)}})
            print(rows[-1])
    out["tails"] = rows; out["tail_limit"] = float(np.exp(1 / (4 * C * NU)))
    # share of the core
    sys_ = [("N", 3, "N, majority spin", 0, 1), ("N", 3, "N, minority spin", 1, 1), ("Ne", 0, "Ne", 0, 1), ("Ar", 0, "Ar", 0, 5), ("P", 3, "P, majority spin", 0, 5)]
    rows, sw = [], {}
    for at, spin, label, s, ncore in sys_:
        m, c, o = uhf(at, spin)
        rho, gr, lap, tau, g2 = on_axis(m, c[s], o[s], r)
        order = np.arange(rho.shape[1])
        core, val = rho[:, order < ncore].sum(1), rho[:, order >= ncore].sum(1)
        tot, w = rho.sum(1), gr.sum(1)
        a = width(tot, w)
        sel = (r > 0.1) & (r < 6)
        i = np.nonzero(sel & (core < 0.01 * val))[0][0]
        row = {"case": label, "r": float(r[i])}
        lc, lv = lap[:, order < ncore].sum(1)[i], lap[:, order >= ncore].sum(1)[i]
        row["ordinary"] = float(abs(lc) / (abs(lc) + abs(lv)))
        for tag, one in (("one_point", True), ("symmetric", False)):
            Lc, Lv = smear(a, r, wq, core, one)[i], smear(a, r, wq, val, one)[i]
            row[tag] = float(abs(Lc) / (abs(Lc) + abs(Lv)))
        rows.append(row); print(row)
        if at in ("Ne", "Ar", "N"):
            sw[label] = cut(tot, w, tau.sum(1), g2.sum(1), r, wq)
    out["core"] = rows
    d = np.exp(-2 * r) / np.pi
    sw["H"] = cut(d, -2 * d, d / 2, d, r, wq)
    out["short_wave"] = []
    for label, (r, wq, d, x) in sw.items():
        keep = (d > 1e-8) & (r > 1e-3)
        row = {"case": label, "m_tau": float(x["m_tau"][keep].min())}
        for k in ("radial_full", "radial_fixed_width", "tangential_full", "tangential_fixed_width"):
            j = np.argmin(np.where(keep, x[k], 9)); row[k] = float(x[k][j]); row[k + "_r"] = float(r[j]); row[k + "_rho"] = float(d[j])
        wt = 4 * np.pi * r ** 2 * wq * d
        row["concave_share"] = float((wt * (x["e_LL"] < 0)).sum() / wt.sum())
        out["short_wave"].append(row); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        out.setdefault("profiles", {})[label] = {"r": r.tolist(), "rho": d.tolist(), **{k: np.asarray(x[k]).tolist() for k in ("radial_full", "radial_fixed_width")}}
    json.dump(out, open(sys.argv[1], "w"))
