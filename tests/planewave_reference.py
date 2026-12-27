"""The reference case of the smeared-gradient operator for another implementation (DESIGN.md, Sec. 4b): python tests/planewave_reference.py [FILE] writes
tests/data/planewave_reference.json. No diagonalization and no symmetry: every number follows from the stated coefficients.

fcc Al (4.05 A, SG15), 30 Ry, one k-point (1/4, 1/8, 0) in units of b_i with weight 1, no spin polarization, four orbitals

    c_n(q) = P_n(q) exp(-q^2/2) for q = k + G (bohr^-1), P = 1, q_x, q_y + i q_z, q_x q_y, orthonormalized in this order (Gram-Schmidt),

occupations per spin 1, 1, 3/4, 1/4; psi_n = Omega^(-1/2) sum_q c_n(q) exp(iqr). Hartree units, H psi at listed Miller indices of G, with every
local field on the stated FFT grid; the electrons are 6, not neutral (v_H has no q = 0 part)."""
import json
import os
import sys

import numpy as np

from xcsb.bench import structures as st
from xcsb.planewave.crystal import Crystal, Pseudo
from xcsb.planewave.functionals import functional
from xcsb.planewave.solver import System

HERE = os.path.dirname(os.path.abspath(__file__))
UPF = os.path.join(HERE, "..", "pseudo", "sg15-1.2", "Al_ONCV_PBE-1.2.upf")
MILLER = [[0, 0, 0], [1, 0, 0], [0, -1, 0], [1, 1, 1], [-2, 1, 0], [2, 1, 2]]


def case(name):
    x = st.fcc("Al", 4.05 * st.BOHR_PER_ANGSTROM)
    cell = Crystal(x.lattice, x.frac, ["Al"], 15.0, symmetry=False)
    cell.kpoints = np.array([[0.25, 0.125, 0.0]])
    s = System(cell, {"Al": Pseudo(UPF)}, lambda c: functional(name, c), nbnd=4)
    o = s.k[0]
    q = o.iq.imag
    P = np.stack([np.ones(o.npw), q[0], q[1] + 1j * q[2], q[0] * q[1]]) * np.exp(-o.kin)
    for i in range(4):
        for j in range(i):
            P[i] = P[i] - (P[j].conj() @ P[i]) * P[j]
        P[i] = P[i] / np.linalg.norm(P[i])
    o.c = P[None]
    e, sp, pot = s.evaluate(np.array([[[1.0, 1.0, 0.75, 0.25]]]))
    x, v = sp[0], pot[0]
    H = s.apply(o, o.c[0], dict(v, u=s.G.u(v["a"])[0]))
    m = np.rint((q.T - cell.kpoints[0] @ cell.B) @ cell.A.T / (2 * np.pi)).astype(int)
    at = [int(np.flatnonzero((m == g).all(1))[0]) for g in MILLER]
    i = [0, 7, cell.n // 2]
    return dict(functional=name, fft_grid=list(cell.shape), plane_waves=o.npw, energies_ha={k: float(y) for k, y in e.items() if k not in ("ion", "smearing", "total")},
                grid_index=i, rho=x["rho"][i].tolist(), a=x["a"][i].tolist(), p=x["p"][:, i].T.tolist(), t=x["t"][i].tolist(),
                v_p=v["vp"][:, i].T.tolist(), v_t=v["vt"][i].tolist(), v_local_total=v["V"][i].tolist(), miller=MILLER,
                h_psi_real=H[:, at].real.tolist(), h_psi_imag=H[:, at].imag.tolist())


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "planewave_reference.json")
    json.dump(dict(code="xcsb.planewave", definition=__doc__.split("\n\n", 1)[1], cases=[case(n) for n in ("PBE", "r2SCAN", "SCH-SI")]), open(out, "w"), indent=1)
