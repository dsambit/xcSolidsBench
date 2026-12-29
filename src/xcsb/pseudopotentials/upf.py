"""UPF files with a model core: density, kinetic-energy density, orbitals.

Sections beyond oncvpsp's own (all but the last one and the header flag as METAPSP writes them and Quantum ESPRESSO 7.6 reads them):
    with_metagga_info="T"     header flag
    PP_NLCC                   core density, 1/bohr^3 (per volume, no 4 pi r^2; written by oncvpsp)
    PP_TAUMOD, PP_TAUATOM     (1/2) sum f |grad phi|^2 of the core and of the valence pseudo atom, Ha/bohr^3, per volume. QE adds the first to
                              its own kin_r/e2 (PW/src/v_of_rho.f90); it reads but does not use the second.
    PP_CORE_ORBITALS          the core orbitals: PP_CORE_CHI.i = u(r) = r R(r) and PP_CORE_DCHI.i = du/dr on the file's grid, with n, l and
                              occupation as attributes. QE skips the section."""
from __future__ import annotations

import re

import numpy as np

from . import core

TOL_NLCC = 1e-6                # density and tau the program unscreened with against those of the orbitals, relative to the maximum
R_FAR, TOL_CHARGE = (3.0, 10.0), 2e-3    # bohr, electrons: where the local potential has to be -z/r and how well (our files: 1e-3 at most)

TOL_NORM = 0.01                # of a projector, on the file's grid (our files: 0.002 at most)


def _section(tag, values, attributes=""):
    rows = "\n".join("".join(f"{x:20.10E}" for x in values[i:i + 4]) for i in range(0, len(values), 4))
    return f'  <{tag} type="real" size="{len(values)}" columns="4"{attributes}>\n{rows}\n  </{tag}>\n'


def finish(text: str, date: str, orbitals, atom) -> str:
    """oncvpsp's UPF text with the date replaced (that of the code, so that a file depends on nothing else) and, if there are core orbitals, the
    sections of the model core."""
    text = re.sub(r'date="[^"]*"', f'date="{date}"', text, count=1)
    if not orbitals:
        return text
    r = data(text, "PP_R")
    near = np.maximum(r, atom.r[0])
    spline = lambda R, dR: core.CubicHermiteSpline(atom.r, R, dR)                                                         # noqa: E731
    valence = [(l, o, spline(R, dR)(near), spline(R, dR)(near, 1)) for l, o, R, dR in atom.pseudo]
    shells = core.shells_at(orbitals, r)
    _same("PP_NLCC", data(text, "PP_NLCC"), core.density(shells))
    if "<PP_TAUMOD" in text:                                                                               # METAPSP, which unscreened with it
        _same("PP_TAUMOD", data(text, "PP_TAUMOD"), core.tau(r, shells))
        new = ""
    else:
        new = _section("PP_TAUMOD", core.tau(r, shells)) + _section("PP_TAUATOM", core.tau(near, valence))
        text = re.sub(r'( *)core_correction="T"', r'\g<0>\n\1with_metagga_info="T"', text, count=1)
    new += f'  <PP_CORE_ORBITALS number="{len(orbitals)}" matching_radius="{orbitals[0].r_m:.6f}">\n'
    for i, (o, (l, occ, R, dR)) in enumerate(zip(orbitals, shells), 1):
        a = f' n="{o.n}" l="{l}" occupation="{occ:.4f}"'
        new += _section(f"PP_CORE_CHI.{i}", r * R, a) + _section(f"PP_CORE_DCHI.{i}", R + r * dR, a)
    new += "  </PP_CORE_ORBITALS>\n"
    return text.replace("</UPF>", new + "</UPF>")


def _same(tag, there, ours):
    """What the program unscreened with is what the orbitals give."""
    if np.abs(there - ours).max() > TOL_NLCC * ours.max():
        raise RuntimeError(f"{tag} is not that of the core orbitals: {np.abs(there - ours).max():.1e} of {ours.max():.1e}")


def check_long_range(text: str):
    """The local potential is that of the valence charge outside the atom (energies in Ry: r V = -2 z). It is not if the program left a valence shell out of
    the density it unscreened with, as it does with fewer projectors than valence shells of one l (2s 3s 4s)."""
    r, v = data(text, "PP_R"), data(text, "PP_LOCAL")
    far = (r > R_FAR[0]) & (r < R_FAR[1])
    error = np.abs(r[far] * v[far] / 2 + float(attribute(text, "PP_HEADER", "z_valence"))).max()
    if error > TOL_CHARGE:
        raise RuntimeError(f"the local potential is off by a charge of {error:.1e} beyond {R_FAR[0]} bohr: as many projectors as valence shells of each l?")


def check_projectors(text: str):
    """Every projector in the file has the norm that the program gave it, 1. METAPSP's writer once left out the third projector of an l and wrote what the memory held."""
    r = data(text, "PP_R")
    for i in range(1, int(attribute(text, "PP_HEADER", "number_of_proj")) + 1):
        b = data(text, f"PP_BETA.{i}")
        norm = np.trapezoid(b[1:] ** 2, r[1:len(b)])                                                       # the program extrapolates to the point r = 0
        if abs(norm - 1) > TOL_NORM:
            raise RuntimeError(f"projector {i} has the norm {norm:.3f}, not 1")


def without_input(text: str, note: str) -> str:
    """The file with PP_INFO, which holds the program's input, replaced by a note."""
    return re.sub(r"<PP_INFO>.*?</PP_INFO>", lambda _: f"<PP_INFO>\n{note}\n  </PP_INFO>", text, count=1, flags=re.S)


def data(text: str, tag: str) -> np.ndarray:
    return np.array(re.search(rf"<{re.escape(tag)}\b[^>]*>(.*?)</{re.escape(tag)}>", text, re.S).group(1).split(), dtype=float)


def attribute(text: str, tag: str, name: str) -> str:
    return re.search(rf'\b{name}\s*=\s*"\s*([^"]*?)\s*"', re.search(rf"<{re.escape(tag)}\b([^>]*)>", text).group(1)).group(1)


def read_core(text: str):
    """(r, rho_core, tau_core, [(n, l, occ, u, du/dr)]) of a file; None without a model core of orbitals."""
    if "<PP_CORE_ORBITALS" not in text:
        return None
    orbitals = []
    for i in range(1, int(attribute(text, "PP_CORE_ORBITALS", "number")) + 1):
        t = f"PP_CORE_CHI.{i}"
        orbitals.append((int(attribute(text, t, "n")), int(attribute(text, t, "l")), float(attribute(text, t, "occupation")), data(text, t),
                         data(text, f"PP_CORE_DCHI.{i}")))
    return data(text, "PP_R"), data(text, "PP_NLCC"), data(text, "PP_TAUMOD"), orbitals
