"""The preconditioner of potential mixing: the screening of a local Thomas-Fermi gas (user 2026-12-27)."""
import numpy as np


def local_thomas_fermi(cell, rho, r, tol=1e-3, steps=60):
    """The step x of the total potential for the residual r = V_out(V_in) - V_in, rho the total density.

    A change x of V_in changes the density by chi0 x, chi0 = -k^2/(4 pi) with k^2(r) = 4 (3 rho/pi)^(1/3) (the local density of states at the Fermi level),
    and the Hartree potential by 4 pi (-lap)^-1 chi0 x. V_out + dV_out = V_in + x then reads

        (-lap + k^2(r)) x = -lap r,

    q^2/(q^2 + k^2) in the uniform gas, x = r in vacuum. No adjustable constant. The operator is symmetric and positive: conjugate gradients on the
    density sphere, preconditioned with the mean of k^2. The equation leaves the constant in V open; x takes that of r."""
    xp = cell.xp
    k2 = 4 * (3 * xp.maximum(rho, 0.0) / np.pi) ** (1 / 3)
    q2, on = cell.q2, cell.sphere
    pre = on / (q2 + float(k2.mean()))
    A = lambda f: cell.to_r(on * (q2 * cell.to_q(f) + cell.to_q(k2 * f)))                                          # noqa: E731
    P = lambda f: cell.to_r(pre * cell.to_q(f))                                                                    # noqa: E731
    dot = lambda a, b: float((a * b).sum())                                                                        # noqa: E731
    b = cell.to_r(on * q2 * cell.to_q(r))
    x = P(b)
    g = b - A(x)
    z = P(g)
    d, gz, stop = z, dot(g, z), tol ** 2 * dot(b, P(b))
    for _ in range(steps):
        if gz <= stop:
            break
        Ad = A(d)
        a = gz / dot(d, Ad)
        x, g = x + a * d, g - a * Ad
        z = P(g)
        new = dot(g, z)
        d, gz = z + new / gz * d, new
    else:
        raise RuntimeError(f"local Thomas-Fermi step: not converged in {steps} iterations")
    return x + (r.mean() - x.mean())
