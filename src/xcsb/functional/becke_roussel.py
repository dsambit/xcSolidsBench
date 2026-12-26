"""Plain Becke-Roussel (1989) exchange with a capped enhancement, exchange only (no correlation, nothing fitted). Per spin:

    Q = [w_L lap rho - 4 (tau - |grad rho|^2 / (8 rho))] / 6,      u = Q / ((2/3) pi^(2/3) rho^(5/3))
    (x - 2) e^(2x/3) / x = u,      x_c = X - softplus(k (X - x)) / k      with F(X) = f_max, k = 8
    e = -(1/2) rho (8 pi rho)^(1/3) G(x_c),    G(x) = e^(x/3) (1 - e^(-x) - x e^(-x)/2) / x

With eta != 0 the solved x is multiplied by 1 + eta m, m = 2 tau_W^2 / (tau_W^2 + tau^2 + TAU_FLOOR^2), before the cap (m = 1 for one
orbital, 0 in the uniform gas; tau_W = |grad rho|^2 / (8 rho)).

Names: "BR" (w_L = 1, the model) and "BR-noLapl" (w_L = 0, a control: the same formula without the Laplacian).
Points with rho_sigma < RHO_MIN carry no energy and no potential.
"""
from __future__ import annotations

import numpy as np

from .contract import PointFunctional, PointInputs, PointOutputs

F_MAX, SHARPNESS, RHO_MIN, TAU_FLOOR = 5.0, 8.0, 1e-9, 1e-8
C_U = (2.0 / 3.0) * np.pi ** (2.0 / 3.0)
C_E = -0.5 * (8.0 * np.pi) ** (1.0 / 3.0)
CX_SPIN = -0.75 * (6.0 / np.pi) ** (1.0 / 3.0)       # e_x^LDA = CX_SPIN rho_sigma^(4/3)
NAMES = {"BR": 1.0, "BR-noLapl": 0.0}


def _g(x):
    """G and G'."""
    p, m = np.exp(x / 3.0), np.exp(-2.0 * x / 3.0)
    g = (p - m) / x - 0.5 * m
    return g, (p / 3.0 + 2.0 * m / 3.0) / x - (p - m) / x ** 2 + m / 3.0


def solve_x(u):
    """Root of (x - 2) e^(2x/3) / x = u: Newton on r = (x - 2)/x - u e^(-2x/3) inside a bracket."""
    un, up = np.maximum(-u, 0.0), np.maximum(u, 0.0)
    lo = np.where(u < 0, 2.0 / (1.0 + un), 2.0)
    hi = np.where(u < 0, 2.0 / (1.0 + un * np.exp(-4.0 / 3.0)), 3.0 + 1.5 * np.log1p(3.0 * up))
    x = 0.5 * (lo + hi)
    for _ in range(60):
        r = (x - 2.0) / x - u * np.exp(-2.0 * x / 3.0)
        lo, hi = np.where(r < 0, x, lo), np.where(r < 0, hi, x)
        xn = x - r * 3.0 * x * x / (2.0 * (x * x - 2.0 * x + 3.0))
        xn = np.where((xn > lo) & (xn < hi), xn, 0.5 * (lo + hi))
        done = np.max(np.abs(xn - x) / x) < 1e-14
        x = xn
        if done:
            break
    return x


def _x_cap():
    lo, hi = 2.0, 60.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if C_E * _g(mid)[0] / CX_SPIN < F_MAX else (lo, mid)
    return 0.5 * (lo + hi)


X_CAP = _x_cap()


class BeckeRoussel(PointFunctional):
    uses_laplacian = True
    is_meta = True

    def __init__(self, name: str, eta: float = 0.0):
        self.name, self.w_lapl, self.eta = name, NAMES[name], eta

    @property
    def provenance(self) -> dict:
        return {"name": self.name, "kind": "becke_roussel", "w_lapl": self.w_lapl, "lambda": 1.0, "f_max": F_MAX,
                "sharpness": SHARPNESS, "rho_min": RHO_MIN, "eta": self.eta}

    def evaluate(self, x: PointInputs) -> PointOutputs:
        ok = x.rho > RHO_MIN
        r = np.where(ok, x.rho, 1.0)
        g2 = np.sum(x.grad ** 2, axis=1)
        q = np.where(ok, (self.w_lapl * x.lapl - 4.0 * (x.tau - g2 / (8.0 * r))) / 6.0, 0.0)
        r53 = r ** (5.0 / 3.0)
        u = q / (C_U * r53)
        z = solve_x(u)
        tw = g2 / (8.0 * r)
        s = tw ** 2 + x.tau ** 2 + TAU_FLOOR ** 2
        f = 1.0 + 2.0 * self.eta * tw ** 2 / s                                  # the modulation; z below is the modulated x
        t = SHARPNESS * (X_CAP - z * f)
        xc = X_CAP - np.logaddexp(0.0, t) / SHARPNESS
        dxc = 1.0 / (1.0 + np.exp(-np.clip(t, -700, 700)))
        dxdu = f * 3.0 * z * z * np.exp(-2.0 * z / 3.0) / (2.0 * (z * z - 2.0 * z + 3.0))
        g, dg = _g(xc)
        e = C_E * r ** (4.0 / 3.0) * g
        e_z = C_E * r ** (4.0 / 3.0) * dg * dxc                                 # d e / d (modulated x)
        e_u = e_z * dxdu
        e_w = e_z * z * 4.0 * self.eta * tw * (s - tw ** 2) / s ** 2             # d e / d tau_W and d e / d tau through the modulation
        e_t = -e_z * z * 4.0 * self.eta * tw ** 2 * x.tau / s ** 2
        e_q = e_u / (C_U * r53)
        dq_r = -g2 / (12.0 * r * r)                                             # d Q / d rho at fixed grad, tau, lap
        m = ok.astype(float)
        d_rho = m * (4.0 / 3.0 * e / r - 5.0 / 3.0 * u * e_u / r + e_q * dq_r - e_w * tw / r)
        d_grad = (m * (e_q / 6.0 + e_w / 4.0) / r)[:, None] * x.grad
        return PointOutputs(float(np.sum(m * e)), d_rho, d_grad, m * (e_t - 2.0 / 3.0 * e_q), m * e_q * self.w_lapl / 6.0,
                            np.zeros_like(x.hess), extra={"e": np.sum(m * e, axis=0)})
