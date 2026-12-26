"""Uniform scaling of exchange, E_x[rho_g] = g E_x[rho] with rho_g(r) = g^3 rho(g r): deviation of both normed smeared forms with all numerical
tolerances, on fixed Hartree-Fock densities.    python scaling.py OUT.json"""
import json
import sys

import jax.numpy as jnp
import numpy as np
from pyscf import dft, gto, scf

import hydrogen as H
from smeared import ETA

GAMMAS = (0.1, 0.2, 0.5, 2.0, 5.0, 10.0)


def main(path):
    out = {"gammas": GAMMAS, "atoms": {}}
    r = np.geomspace(2e-4, 14.0, 700); w = r * np.log(r[1] / r[0]); w[[0, -1]] *= 0.5
    for sym, spin in (("H", 1), ("Ne", 0), ("P", 3), ("Ar", 0)):
        m = gto.M(atom=sym, spin=spin, basis="unc-aug-cc-pvtz", verbose=0)
        P = scf.UHF(m).run().make_rdm1()
        ao = dft.numint.eval_ao(m, np.stack([0 * r, 0 * r, r], 1), deriv=2)
        T = [dft.numint.eval_rho(m, ao, P[s], xctype="MGGA", with_lapl=True) for s in range(2 if spin else 1)]

        def ex(form, g):
            e = 0.0
            for t in T:
                k = t[0] > 1e-9
                if k.any():
                    d, dr, tau, lap = t[0][k] * g ** 3, t[3][k] * g ** 4, t[5][k] * g ** 5, t[4][k] * g ** 5
                    L = H.smeared(form, r[k] / g, w[k] / g, d, dr ** 2)
                    e += float(jnp.sum(4 * jnp.pi * r[k] ** 2 * w[k] / g ** 3 * H.e_x(d, dr ** 2, tau, L, ETA[f"BR-{form}-H"])))
            return e
        out["atoms"][sym] = {f: [ex(f, g) / (g * ex(f, 1.0)) - 1 for g in GAMMAS] for f in ("avg", "gauss")}
        print(sym, {f: " ".join(f"{100 * x:+.4f}%" for x in v) for f, v in out["atoms"][sym].items()}, flush=True)
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
