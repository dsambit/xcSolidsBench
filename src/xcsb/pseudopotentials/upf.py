"""UPF files with a model core: density, kinetic-energy density, orbitals.

Sections beyond oncvpsp's own (the first three and the header flag as METAPSP writes them and Quantum ESPRESSO 7.6 reads them):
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

TOL_NLCC = 1e-6                # the density oncvpsp unscreened with against that of the orbitals, relative to its maximum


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
    rho, nlcc = core.density(shells), data(text, "PP_NLCC")
    if np.abs(rho - nlcc).max() > TOL_NLCC * rho.max():
        raise RuntimeError(f"PP_NLCC is not the density of the core orbitals: {np.abs(rho - nlcc).max():.1e} of {rho.max():.1e}")
    new = _section("PP_TAUMOD", core.tau(r, shells)) + _section("PP_TAUATOM", core.tau(near, valence))
    new += f'  <PP_CORE_ORBITALS number="{len(orbitals)}" matching_radius="{orbitals[0].r_m:.6f}">\n'
    for i, (o, (l, occ, R, dR)) in enumerate(zip(orbitals, shells), 1):
        a = f' n="{o.n}" l="{l}" occupation="{occ:.4f}"'
        new += _section(f"PP_CORE_CHI.{i}", r * R, a) + _section(f"PP_CORE_DCHI.{i}", R + r * dR, a)
    new += "  </PP_CORE_ORBITALS>\n"
    text = re.sub(r'( *)core_correction="T"', r'\g<0>\n\1with_metagga_info="T"', text, count=1)
    return text.replace("</UPF>", new + "</UPF>")


def data(text: str, tag: str) -> np.ndarray:
    return np.array(re.search(rf"<{re.escape(tag)}\b[^>]*>(.*?)</{re.escape(tag)}>", text, re.S).group(1).split(), dtype=float)


def attribute(text: str, tag: str, name: str) -> str:
    return re.search(rf'\b{name}\s*=\s*"\s*([^"]*?)\s*"', re.search(rf"<{re.escape(tag)}\b([^>]*)>", text).group(1)).group(1)


def read_core(text: str):
    """(r, rho_core, tau_core, [(n, l, occ, u, du/dr)]) of a file; None without a model core with tau."""
    if 'with_metagga_info="T"' not in text:
        return None
    orbitals = []
    for i in range(1, int(attribute(text, "PP_CORE_ORBITALS", "number")) + 1):
        t = f"PP_CORE_CHI.{i}"
        orbitals.append((int(attribute(text, t, "n")), int(attribute(text, t, "l")), float(attribute(text, t, "occupation")), data(text, t),
                         data(text, f"PP_CORE_DCHI.{i}")))
    return data(text, "PP_R"), data(text, "PP_NLCC"), data(text, "PP_TAUMOD"), orbitals
