"""libxc functionals at a set of points, through pyscf's bundled libxc (numpy arrays; spin-polarized always)."""
from __future__ import annotations

import numpy as np

CODES = {
    "PBE": "GGA_X_PBE,GGA_C_PBE",
    "r2SCAN": "MGGA_X_R2SCAN,MGGA_C_R2SCAN",
    "TPSS": "MGGA_X_TPSS,MGGA_C_TPSS",
}


class Libxc:
    """name: one of CODES, or a libxc code of a GGA or a tau meta-GGA without exact exchange."""

    def __init__(self, name):
        from pyscf.dft import libxc
        self.name, self.code, self._libxc = name, CODES.get(name, name), libxc
        self.kind = libxc.xc_type(self.code)
        if self.kind not in ("GGA", "MGGA") or libxc.is_hybrid_xc(self.code) or libxc.needs_laplacian(self.code):
            raise ValueError(f"{name}: only GGAs and tau meta-GGAs without exact exchange and Laplacian")

    def __call__(self, rho, grad, tau):
        """(e, (de/drho, de/dgrad, de/dtau)) from the spin densities rho (2, n), their gradients (2, 3, n) and tau (2, n), tau = (1/2) sum |grad psi|^2;
        e the energy per volume (Ha/bohr^3). Points without density give 0."""
        r = np.zeros((2, 6 if self.kind == "MGGA" else 4, rho.shape[1]))                     # rho, grad, (Laplacian, tau)
        r[:, 0], r[:, 1:4] = rho, grad
        if self.kind == "MGGA":
            r[:, 5] = tau
        exc, (v, s, *more) = self._libxc.eval_xc(self.code, r, spin=1, deriv=1)[:2]          # s: up-up, up-down, down-down; more: Laplacian, tau
        g = 2 * s[:, 0] * grad[0] + s[:, 1] * grad[1], 2 * s[:, 2] * grad[1] + s[:, 1] * grad[0]
        return exc * rho.sum(0), (v.T, np.stack(g), more[1].T if self.kind == "MGGA" else np.zeros_like(rho))
