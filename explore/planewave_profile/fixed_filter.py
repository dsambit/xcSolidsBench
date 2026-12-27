"""python -m xcsb.planewave with the earlier preconditioner of V, q^2/(q^2 + 1), in place of the local Thomas-Fermi step: the baseline of the iteration
counts. Same arguments; the converged energies must agree."""
from xcsb.planewave import solver
from xcsb.planewave.__main__ import main


def fixed(cell, rho, r):
    q2 = cell.xp.where(cell.q2 > 1e-12, cell.q2, 1e9)                          # a constant shift is not damped
    return cell.to_r(cell.to_q(r) * (q2 / (q2 + 1)))


solver.local_thomas_fermi = fixed
main()
