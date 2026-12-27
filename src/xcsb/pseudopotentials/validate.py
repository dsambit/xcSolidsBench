"""Tests of a generated pseudopotential against the all-electron atom.

r2SCAN on frozen PBE orbitals: E_xc of the reference atom's orbitals with other occupations or spins, minus that of the reference occupations.
Three errors (pseudo minus all-electron), in meV:
    total       of that difference itself. Most of its error is linear in the occupations and is compensated by the PBE unscreening;
    beyond PBE  of the same difference of E_xc[r2SCAN] - E_xc[PBE]: to first order in r2SCAN - PBE the error the r2SCAN total energies have in
                addition to those of the PBE ones (kinetic, Hartree and ionic energies are those of the same orbitals);
    nonlinear   without the part linear in the change of the occupations: what would remain with a pseudopotential made with r2SCAN itself.
                For spin polarization at fixed occupations it is the total error, there is no linear part."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..functional.contract import PointInputs
from ..functional.libxc import LibxcFunctional
from . import core, generate
from .upf import data

MEV = 27211.386
# spin-polarized cases: {element: {name: (occupations that change, unpaired electrons)}}
POLARIZED = {
    "Mg": {"3s1 M=1": ({(3, 0): 1}, {(3, 0): 1})},
    "Al": {"M=1": ({}, {(3, 1): 1}), "3s1 3p2 M=3": ({(3, 0): 1, (3, 1): 2}, {(3, 0): 1, (3, 1): 2})},
    "Si": {"M=2": ({}, {(3, 1): 2})},
    "O": {"M=2": ({}, {(2, 1): 2})},
    "Fe": {"M=2": ({}, {(3, 2): 2}), "M=4": ({}, {(3, 2): 4})},
    "Ni": {"M=2": ({}, {(3, 2): 2})},
}


# ------------------------------------------------------------------------------------------------------------ oncvpsp's own output
def ghosts(out: str) -> list[str]:
    return [" ".join(x.split()) for x in out.splitlines() if "GHOST(" in x]


def log_derivatives(out: str, windows=((-1, 1), (1, 3), (3, 5))) -> dict:
    """{l: largest |atan difference| all-electron - pseudo in each energy window (Ha)}."""
    d = np.array([x.split()[1:] for x in out.splitlines() if re.match(r"! +\d", x)], float)
    diff = (d[:, 2] - d[:, 3] + np.pi / 2) % np.pi - np.pi / 2
    return {int(l): [float(np.abs(diff[(d[:, 0] == l) & (d[:, 1] > a) & (d[:, 1] < b)]).max()) for a, b in windows] for l in np.unique(d[:, 0])}


def excitations(out: str) -> list[tuple[float, float]]:
    """[(all-electron excitation energy, error of the pseudo atom)] of the test configurations after the reference one, Ha."""
    num = lambda s: float(s.replace("D", "E"))                                                                               # noqa: E731
    ae = [num(x) for x in re.findall(r"AE_tst=\s*\S+\s+dif=\s*(\S+)", out)]
    return list(zip(ae, [-num(x) for x in re.findall(r"PSP excitation error=\s*(\S+)", out)]))[1:]


def replay(external: Path, name: str) -> tuple[float, float] | None:
    """The PseudoDojo model core once made by oncvpsp, once read back through MODEL_CORE: the largest differences of PP_LOCAL (Ry) and of the
    excitation errors (Ha). None for an input without model core."""
    inp, runs, exe = generate.pseudodojo_input(external, name), external / "pseudopotentials/runs" / name, generate.program(external)
    if inp.lines[inp._icmod][0] == "0":
        return None
    a, atom, _ = generate.run(exe, inp.text(), runs / "pseudodojo-core")
    folder = runs / "pseudodojo-core-read"
    folder.mkdir(exist_ok=True)
    generate.write_model_core(folder, atom.r, atom.model, atom.rc[0])
    b, _, _ = generate.run(exe, inp.text(icmod=6), folder)
    return float(np.abs(data(a, "PP_LOCAL") - data(b, "PP_LOCAL")).max()), max(abs(x[1] - y[1]) for x, y in zip(excitations(a), excitations(b)))


# ------------------------------------------------------------------------------------------------------------------ r2SCAN, frozen
def exc(atom, functional, core_fields, valence, occupations):
    """E_xc (Ha) of the core fields (rho, drho/dr, tau) and the valence shells with occupations (spin, shell)."""
    p = []
    for occ in occupations:
        s = [(l, o, R, dR) for (l, _, R, dR), o in zip(valence, occ)]
        p.append([0.5 * c + v for c, v in zip(core_fields, (core.density(s), core.density_gradient(s), core.tau(atom.r, s)))])
    p = np.array(p)
    on = p[:, 0].sum(0) > 1e-12
    rho, slope, tau = p[:, 0, on], p[:, 1, on], p[:, 2, on]
    z = np.zeros_like(rho)
    out = functional.evaluate(PointInputs(rho, np.stack([slope, z, z], axis=1), tau, z, np.zeros((2, 6, rho.shape[1]))))
    return float(np.sum(atom.w[on] * out.extra["e"]))


def fields(r, shells):
    return (core.density(shells), core.density_gradient(shells), core.tau(r, shells)) if shells else (np.zeros_like(r),) * 3


def frozen_errors(atom, element, states, cases) -> dict:
    """{configuration: (all-electron, {case: errors})}, each (total, beyond PBE, nonlinear) in meV. states = [(n, l, f)] of the valence shells;
    cases = {name: the core fields that go with the pseudo valence}."""
    functionals = LibxcFunctional("r2SCAN"), LibxcFunctional("PBE")
    configs = {k: (v, {}) for k, v in generate.CONFIGURATIONS.get(element, {}).items()} | POLARIZED.get(element, {})
    ref = np.array([[f / 2 for _, _, f in states]] * 2)

    def differences(core_fields, valence):
        out, e = {}, lambda k, x: exc(atom, functionals[k], core_fields, valence, x)                                         # noqa: E731
        for name, (occ, unpaired) in configs.items():
            f = np.array([occ.get((n, l), f0) for n, l, f0 in states], float)
            m = np.array([unpaired.get((n, l), 0) for n, l, _ in states], float)
            step = np.array([f + m, f - m]) / 2 - ref
            r2scan, pbe = (e(k, ref + step) - e(k, ref) for k in (0, 1))
            linear = (e(0, ref + 0.02 * step) - e(0, ref - 0.02 * step)) / 0.04
            out[name] = MEV * np.array([r2scan, r2scan - pbe, r2scan - linear])
        return out
    ae = differences(fields(atom.r, atom.core), atom.valence)
    ps = {name: differences(c, atom.pseudo) for name, c in cases.items()}
    return {k: (ae[k], {name: ps[name][k] - ae[k] for name in cases}) for k in configs}


# ------------------------------------------------------------------------------------------------------------------------ report
def report(external: Path, name: str):
    """Print all tests of the pseudopotential `name` from its generation runs."""
    inp, runs, exe = generate.pseudodojo_input(external, name), external / "pseudopotentials/runs" / name, generate.program(external)
    out, atom, e_cut = generate.run(exe, inp.text(icmod=0), runs / "atom")
    orbitals = core.model_core(atom.r, atom.core, atom.n, atom.rc[0], np.sqrt(2 * e_cut)) if inp.nc else []
    if orbitals:
        out = (runs / "final/output").read_text()
    print("  ghosts:", "; ".join(ghosts(out)) or "none")
    print("  log derivatives, largest |difference| for -1..1, 1..3, 3..5 Ha:",
          "  ".join(f"l={l} " + "/".join(f"{x:.3f}" for x in v) for l, v in log_derivatives(out).items()))
    for config, (ae, err) in zip(generate.CONFIGURATIONS.get(inp.element, {}), excitations(out)):
        print(f"  PBE excitation {config}: all-electron {ae * 27.211386:.4f} eV, pseudo atom off by {err * MEV:.2f} meV")
    if not orbitals:
        return
    x = replay(external, name)
    if x:
        print(f"  PseudoDojo core read back: PP_LOCAL changes by {x[0]:.1e} Ry at most, excitation errors by {x[1]:.1e} Ha")
    r, shells = atom.r, core.shells_at(orbitals, atom.r)
    at = np.linspace(0, 6, 601)
    ripple = lambda f: np.abs(core.band_limited(r, atom.w, f, 2 * np.sqrt(2 * e_cut), at) - np.interp(at, r, f)).max()      # noqa: E731
    print(f"  largest error of the band-limited density, tau (cutoff {4 * e_cut:g} Ha): core {ripple(core.density(shells)):.0e}, "
          f"{ripple(core.tau(r, shells)):.0e}; valence {ripple(core.density(atom.pseudo)):.0e}, {ripple(core.tau(r, atom.pseudo)):.0e}")
    model = fields(r, shells)
    cases = {"no core": fields(r, []), "rho core": (model[0], model[1], 0 * r), "rho + tau core": model, "exact core": fields(r, atom.core)}
    if x:
        dojo = generate.Atom(runs / "pseudodojo-core/ATOM_STATES").model
        cases["PseudoDojo rho core"] = (dojo, np.gradient(dojo, r), 0 * r)
    table(frozen_errors(atom, inp.element, inp.states[inp.nc:], cases))


def table(errors):
    print("  r2SCAN, frozen orbitals, meV: total / beyond PBE / nonlinear")
    row = lambda v: " /".join(f"{x:8.0f}" for x in v)                                                                        # noqa: E731
    for config, (ae, cases) in errors.items():
        print(f"    {config:12} {'all-electron value':20} {row(ae)}")
        for name, v in cases.items():
            print(f"    {'':12} {name:20} {row(v)}")
