"""The model core: smooth pseudo core orbitals and what follows from them.

A shell is (l, occ, R, dR) on a radial grid r: the density of a set of shells is sum occ R^2/(4 pi) (the convention of xchole's
filtered_gradient.radial, which takes such lists directly). Hartree atomic units.

Every core orbital of the reference atom is kept beyond one radius r_m and continued inside by

    R(r) = r^l exp(P(r^2)),     P of degree ORDER + FREE in r^2.

The first ORDER + 1 coefficients are fixed by the value and ORDER derivatives at r_m. The other FREE ones minimize the kinetic energy of the
orbital in wave vectors beyond q_c, the criterion by which oncvpsp makes the valence orbitals smooth; q_c = sqrt(2 E_cut) is the
pseudopotential's own plane-wave cutoff. The orbital has no node and no cusp. Its norm is not that of the core orbital, and nothing needs it to
be. Density and kinetic-energy density are those of these orbitals, hence tau >= tau_W for the core and for core + valence.

r_m is the smallest core radius of the pseudopotential: inside it the valence orbitals are pseudo orbitals and there is no all-electron density
for the core to be consistent with; beyond it the core is the all-electron one. It is the largest radius with that property, so the softest core."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.polynomial import polyder, polyfit, polyval
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import least_squares
from scipy.special import spherical_jn

ORDER, FREE = 4, 4         # continuous derivatives at r_m; coefficients left for the smoothness
DEEP = 1e-6                # a core shell with less than this beyond r_m has no model
FIT = 10                   # points on each side of r_m from which the derivatives there are taken


# ------------------------------------------------------------------------------------------------------------ densities of shells
def density(shells):
    return sum(o * R * R for _, o, R, _ in shells) / (4 * np.pi)


def density_gradient(shells):
    return sum(2 * o * R * dR for _, o, R, dR in shells) / (4 * np.pi)


def tau(r, shells):
    """(1/2) sum occ |grad phi|^2, the angular part included; r = 0 allowed (R/r is dR/dr there)."""
    t, x = np.zeros_like(r), np.where(r > 0, r, 1.0)
    for l, o, R, dR in shells:
        t += o / (8 * np.pi) * (dR ** 2 + l * (l + 1) * np.where(r > 0, R / x, dR) ** 2)
    return t


# ---------------------------------------------------------------------------------------------------------------- continuation
def taylor(r, R, l, i):
    """Coefficients c_k of ln(R/r^l) = sum_k c_k (r^2/r_i^2 - 1)^k, k = 0 ... ORDER, from a polynomial through the points about r_i."""
    w = slice(i - FIT, i + FIT + 1)
    x = r[w] ** 2 / r[i] ** 2 - 1
    s = np.abs(x).max()
    return (polyfit(x / s, np.log(R[w] / r[w] ** l), 10) / s ** np.arange(11))[:ORDER + 1]


def inside(r, r_m, l, c):
    """(R, dR/dr) of the closed form."""
    y, rl = (r / r_m) ** 2 - 1, r ** l
    g = np.exp(polyval(y, c))
    return rl * g, ((l * r ** (l - 1) if l else 0.0) + rl * polyval(y, polyder(c)) * 2 * r / r_m ** 2) * g


def continuation(r, R, l, i, q_c):
    """All coefficients of P(y), y = r^2/r_i^2 - 1, for the orbital R (positive about r_i) on a logarithmic grid."""
    q = np.linspace(q_c, 5 * q_c, 201)
    j = np.array([spherical_jn(l, x * r) for x in q]) * r ** 3 * np.log(r[1] / r[0]) * (q ** 2 * np.sqrt((q[1] - q[0]) / np.pi))[:, None]
    fixed, beyond, inner = taylor(r, R, l, i), j[:, i + 1:] @ R[i + 1:], r[:i + 1]

    def residual(free):                                      # its square is the kinetic energy beyond q_c
        return beyond + j[:, :i + 1] @ inside(inner, r[i], l, np.concatenate([fixed, free]))[0]
    y = (inner / r[i]) ** 2 - 1                                                       # start: ln(R/r^l) as straight as possible in r^2
    start = np.linalg.lstsq(np.array([y ** (ORDER + 1 + k) for k in range(FREE)]).T, -polyval(y, np.r_[0, 0, fixed[2:]]), rcond=None)[0]
    return np.concatenate([fixed, least_squares(residual, start, method="lm", xtol=1e-12, ftol=1e-12).x])


@dataclass
class Orbital:
    """One pseudo core orbital: the closed form up to r_m, the all-electron table (values and slopes) beyond it."""
    n: int
    l: int
    occ: float
    r_m: float
    c: np.ndarray
    r: np.ndarray
    R: np.ndarray
    dR: np.ndarray

    def __call__(self, r):
        """(R, dR/dr) at the points r."""
        table, x = CubicHermiteSpline(self.r, self.R, self.dR), np.clip(r, self.r[0], self.r[-1])
        near = r <= self.r_m
        R, dR = inside(np.where(near, r, self.r_m), self.r_m, self.l, self.c)
        return np.where(near, R, table(x)), np.where(near, dR, table(x, 1))


def model_core(r, shells, n, r_m, q_c):
    """The pseudo core orbitals [Orbital] of the all-electron core shells (principal quantum numbers n) on oncvpsp's grid, matched at the grid
    point r_m. A deep shell, whose r R(r) beyond r_m is below DEEP of its maximum (often cut to zero there), is left out."""
    i, out = int(np.argmin(np.abs(r - r_m))), []
    for k, (l, o, R, dR) in zip(n, shells):
        if abs(r[i + FIT] * R[i + FIT]) < DEEP * np.abs(r * R).max():
            continue
        s = np.sign(R[i])
        if np.any(s * R[i - FIT:] < 0):
            raise ValueError(f"core shell n = {k}, l = {l} has a node beyond r_m = {r[i]:.3f}")
        out.append(Orbital(k, l, o, float(r[i]), continuation(r, s * R, l, i, q_c), r, s * R, s * dR))
    return out


def shells_at(orbitals, r):
    return [(o.l, o.occ, *o(r)) for o in orbitals]


# -------------------------------------------------------------------------------------------------------- plane-wave convergence
def kinetic_cutoffs(orbitals, errors, q_max=60.0):
    """The plane-wave cutoffs (Ha) beyond which the kinetic energy per electron of every core orbital is below each of the errors (Ha), as oncvpsp's
    hints for the valence orbitals."""
    q, worst = np.linspace(0.0, q_max, 1201), np.zeros(len(errors))
    for o in orbitals:
        r, R = o.r, o(o.r)[0]
        w = r ** 3 * np.log(r[1] / r[0]) * R
        e = q ** 4 / np.pi * np.array([spherical_jn(o.l, x * r) @ w for x in q]) ** 2                         # 1/2 q^4 (2/pi) |int r^2 R j_l|^2
        beyond = np.cumsum(((e[1:] + e[:-1]) / 2)[::-1])[::-1] * q[1]
        worst = np.maximum(worst, [q[np.flatnonzero(beyond > x).max(initial=-1) + 1] for x in errors])
    return worst ** 2 / 2


def in_sphere(orbitals, e_cut, r):
    """The shells at the radii r made of the plane waves up to e_cut (Ha) only, as a plane-wave program has them."""
    q, h = np.linspace(0.0, np.sqrt(2 * e_cut), 401, retstep=True)
    s, out = np.r_[0.5, np.ones(399), 0.5] * h * 2 / np.pi * q * q, []
    for o in orbitals:
        f = s * (np.array([spherical_jn(o.l, x * o.r) for x in q]) @ (o.r ** 3 * np.log(o.r[1] / o.r[0]) * o(o.r)[0]))
        out.append((o.l, o.occ, f @ np.array([spherical_jn(o.l, x * r) for x in q]), f @ np.array([x * spherical_jn(o.l, x * r, True) for x in q])))
    return out


def band_limited(r, w, f, q_max, at):
    """The spherical function f (table on r, quadrature weights w with 4 pi r^2) with its wave vectors beyond q_max removed, at the points `at`."""
    q, h = np.linspace(0.0, q_max, 401, retstep=True)
    s = np.r_[1, np.tile([4, 2], 199), 4, 1] * h / 3
    return (s * q * q * (np.sinc(np.outer(q, r) / np.pi) @ (w * f))) @ np.sinc(np.outer(q, at) / np.pi) / (2 * np.pi ** 2)
