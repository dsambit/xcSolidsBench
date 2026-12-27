"""Quintic interpolating splines as sums of B-splines, on any array module (the separated kernels of kernels.py and pairs.py)."""
from __future__ import annotations

import numpy as np

DEG = 5


def bspline(knots, n, t, nder, xp=np):
    """(first index, [B, B', .. B^(nder)] each (6, len(t))) of the non-zero quintic B-splines (n functions on knots) at t."""
    kn = xp.asarray(knots)
    k = xp.clip(xp.searchsorted(kn, t, side="right") - 1, DEG, n - 1)
    low = [[xp.ones_like(t)]]
    for p in range(1, DEG + 1):                                           # Cox-de Boor: the values of every degree
        N, saved = [], xp.zeros_like(t)
        for r in range(p):
            right, left = kn[k + r + 1], kn[k + 1 - p + r]
            q = low[-1][r] / (right - left)
            N.append(saved + (right - t) * q)
            saved = (t - left) * q
        N.append(saved)
        low.append(N)
    out = [xp.stack(low[DEG])]
    for d in range(1, nder + 1):                                          # B^(d) from the functions of degree DEG - d
        v = low[DEG - d]
        for p in range(DEG - d + 1, DEG + 1):
            w = [xp.zeros_like(t) for _ in range(p + 1)]
            for r in range(p):
                q = p * v[r] / (kn[k + r + 1] - kn[k + 1 - p + r])
                w[r] = w[r] - q
                w[r + 1] = w[r + 1] + q
            v = w
        out.append(xp.stack(v))
    return k - DEG, out


def spline(nodes):
    """(knots, C (basis, node)): the interpolating spline's coefficients from the values at the nodes."""
    from scipy.interpolate import make_interp_spline
    s = make_interp_spline(nodes, np.eye(len(nodes)), k=DEG)
    return s.t, s.c
