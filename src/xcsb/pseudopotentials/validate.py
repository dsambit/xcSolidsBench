"""Tests of a generated pseudopotential against the all-electron atom.

The meta-GGA on frozen orbitals: E_xc of the reference atom's orbitals with other occupations or spins, minus that of the reference occupations.
Three errors (pseudo minus all-electron), in meV:
    total       of that difference itself. Most of its error is linear in the occupations and is compensated by the PBE unscreening;
    beyond PBE  of the same difference of E_xc[r2SCAN] - E_xc[PBE]: to first order in r2SCAN - PBE the error the r2SCAN total energies have in
                addition to those of the PBE ones (kinetic, Hartree and ionic energies are those of the same orbitals);
    nonlinear   without the part linear in the change of the occupations: what remains with a pseudopotential made with the same functional.
                For spin polarization at fixed occupations it is the total error, there is no linear part.
The meta-GGA is r2SCAN for the PBE pseudopotentials and r2SCAN-reg for its own ones, for which only the last error matters."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from nonlocalxcpw.libxc import Libxc
from . import core, generate
from .output import diagnostics, excitations, ghosts, log_derivatives
from .upf import data

MEV = 27211.386
# spin-polarized cases: {element: {name: (occupations that change, unpaired electrons)}}
POLARIZED = {
    "Mg": {"3s1 M=1": ({(3, 0): 1}, {(3, 0): 1})},
    "Al": {"M=1": ({}, {(3, 1): 1}), "3s1 3p2 M=3": ({(3, 0): 1, (3, 1): 2}, {(3, 0): 1, (3, 1): 2})},
    "Si": {"M=2": ({}, {(3, 1): 2})},
    "O": {"M=2": ({}, {(2, 1): 2})},
    "Fe": {"M=2": ({}, {(3, 2): 2}), "M=4": ({}, {(3, 2): 4})},
    "Co": {"M=1": ({}, {(3, 2): 1}), "M=3": ({}, {(3, 2): 3})},
    "Ni": {"M=2": ({}, {(3, 2): 2})},
}
META = {"PBE": "r2SCAN", "r2SCAN-reg": "r2SCAN-reg"}


def replay(external: Path, name: str) -> tuple[float, float] | None:
    """The PseudoDojo model core once made by oncvpsp, once read back through MODEL_CORE: the largest differences of PP_LOCAL (Ry) and of the
    excitation errors (Ha). None for an input without model core."""
    code = generate.ONCVPSP
    inp, runs, exe = generate.pseudodojo_input(external, name, code), generate.runs_of(external, name, code), generate.executable(external, code)
    if inp.lines[inp._icmod][0] == "0":
        return None
    a, atom, _ = generate.run(exe, inp.text(), runs / "pseudodojo-core", code)
    folder = runs / "pseudodojo-core-read"
    folder.mkdir(exist_ok=True)
    generate.write_model_core(folder, atom.r, atom.model, 0 * atom.r, atom.rc[0])
    b, _, _ = generate.run(exe, inp.text(icmod=6), folder, code)
    return float(np.abs(data(a, "PP_LOCAL") - data(b, "PP_LOCAL")).max()), max(abs(x[1] - y[1]) for x, y in zip(excitations(a), excitations(b)))


# --------------------------------------------------------------------------------------------------------------- meta-GGA, frozen
def functional(name):
    """f(rho, grad, tau) of nonlocalxcpw; r2SCAN-reg is the project's own."""
    if name == "r2SCAN-reg":
        from xchole.benchmarks.r2scan_reg import FUNCTIONAL
        return FUNCTIONAL
    return Libxc(name)


def exc(atom, f, core_fields, valence, occupations):
    """E_xc (Ha) of the core fields (rho, drho/dr, tau) and the valence shells with occupations (spin, shell)."""
    p = []
    for occ in occupations:
        s = [(l, o, R, dR) for (l, _, R, dR), o in zip(valence, occ)]
        p.append([0.5 * c + v for c, v in zip(core_fields, (core.density(s), core.density_gradient(s), core.tau(atom.r, s)))])
    p = np.array(p)
    on = p[:, 0].sum(0) > 1e-12
    if not on.any():                                         # the ion of H
        return 0.0
    rho, slope, tau = p[:, 0, on], p[:, 1, on], p[:, 2, on]
    z = np.zeros_like(rho)
    return float(atom.w[on] @ f(rho, np.stack([slope, z, z], axis=1), tau)[0])


def fields(r, shells):
    return (core.density(shells), core.density_gradient(shells), core.tau(r, shells)) if shells else (np.zeros_like(r),) * 3


def configurations(element) -> dict:
    """{name: (occupations that change, unpaired electrons)} of the elements studied in detail."""
    return {k: (v, {}) for k, v in generate.CONFIGURATIONS.get(element, {}).items()} | POLARIZED.get(element, {})


def frozen_errors(atom, states, configs, cases, meta="r2SCAN") -> dict:
    """{configuration: (all-electron, {case: errors})}, each (total, beyond PBE, nonlinear) in meV. states = [(n, l, f)] of the valence shells;
    configs as above; cases = {name: the core fields that go with the pseudo valence}."""
    functionals = functional(meta), functional("PBE")
    ref = np.array([[f / 2 for _, _, f in states]] * 2)

    def differences(core_fields, valence):
        out, e = {}, lambda k, x: exc(atom, functionals[k], core_fields, valence, x)                                         # noqa: E731
        for name, (occ, unpaired) in configs.items():
            f = np.array([occ.get((n, l), f0) for n, l, f0 in states], float)
            m = np.array([unpaired.get((n, l), 0) for n, l, _ in states], float)
            step = np.array([f + m, f - m]) / 2 - ref
            full, pbe = (e(k, ref + step) - e(k, ref) for k in (0, 1))
            linear = (e(0, ref + 0.02 * step) - e(0, ref - 0.02 * step)) / 0.04
            out[name] = MEV * np.array([full, full - pbe, full - linear])
        return out
    ae = differences(fields(atom.r, atom.core), atom.valence)
    ps = {name: differences(c, atom.pseudo) for name, c in cases.items()}
    return {k: (ae[k], {name: ps[name][k] - ae[k] for name in cases}) for k in configs}


def atom_tests(x: generate.Result, meta: str) -> dict:
    """The entry `atom_tests_meV` of the manifest, two tests every atom has: {test: [all-electron value, error of the pseudo atom]}, frozen orbitals.
    spin: the open shells fully polarized (absent for closed shells), total; ion: one electron less in the outermost shell, nonlinear part."""
    states, room = x.inp.states[x.inp.nc:], lambda l: 2 * (2 * l + 1)                                                       # noqa: E731
    n, l, f = max(s for s in states if s[2] > 0)
    spin = {(n_, l_): min(f_, room(l_) - f_) for n_, l_, f_ in states if 0 < f_ < room(l_)}
    configs = {"ion": ({(n, l): f - 1}, {})} | ({"spin": ({}, spin)} if spin else {})
    r = x.atom.r
    e = frozen_errors(x.atom, states, configs, {"file": fields(r, core.shells_at(x.orbitals, r))}, meta)
    return {k: [round(float(v[{"spin": 0, "ion": 2}[k]]), 1) for v in (ae, err["file"])] for k, (ae, err) in e.items()}


def cut_core(x: generate.Result, meta: str, r_max=12.0) -> float:
    """Error of E_xc (meV) of the atom when the model core orbitals consist of the plane waves up to the cutoff (hint normal) only."""
    if not x.orbitals:
        return 0.0
    r, occ = x.atom.r, np.array([[f / 2 for _, _, f in x.inp.states[x.inp.nc:]]] * 2)
    near = lambda shells: [(l, o, np.where(r < r_max, R, 0), np.where(r < r_max, dR, 0)) for l, o, R, dR in shells]                # noqa: E731
    a, b = (exc(x.atom, functional(meta), fields(r, near(s)), x.atom.pseudo, occ) for s in (core.in_sphere(x.orbitals, x.e_cut, r), core.shells_at(x.orbitals, r)))
    return round(MEV * (a - b), 2)


# ------------------------------------------------------------------------------------------------------------------------ report
def report(external: Path, name: str, program: generate.Program):
    """Print all tests of the pseudopotential `name`. Repeats its two runs."""
    x = generate.make(external, name, program)
    inp, atom, orbitals = x.inp, x.atom, x.orbitals
    print("  ghosts:", "; ".join(f"l={l} {e:.2f} Ha" + (f", <r>/r_c {q:.2f}" if q else " BOUND") for l, e, q in ghosts(x.out)) or "none")
    print("  states: energy (Ha), its error, norm - 1, slope - 1:",
          "  ".join(f"l={l}: {e:.3f} {de:.0e} {n:.0e} {s:.0e}" for l, e, de, n, s in diagnostics(x.out)))
    print("  log derivatives, largest |difference| for -1..1, 1..3, 3..5 Ha:",
          "  ".join(f"l={l} " + "/".join(f"{x:.3f}" for x in v) for l, v in log_derivatives(x.out).items()))
    for config, (ae, err) in zip(generate.CONFIGURATIONS.get(inp.element, {}), excitations(x.out)):
        print(f"  excitation {config}: all-electron {ae * 27.211386:.4f} eV, pseudo atom off by {err * MEV:.2f} meV")
    if not orbitals:
        return
    r, shells = atom.r, core.shells_at(orbitals, atom.r)
    at = np.linspace(0, 6, 601)
    ripple = lambda f: np.abs(core.band_limited(r, atom.w, f, 2 * np.sqrt(2 * x.e_cut), at) - np.interp(at, r, f)).max()    # noqa: E731
    print(f"  largest error of the band-limited density, tau (cutoff {4 * x.e_cut:g} Ha): core {ripple(core.density(shells)):.0e}, "
          f"{ripple(core.tau(r, shells)):.0e}; valence {ripple(core.density(atom.pseudo)):.0e}, {ripple(core.tau(r, atom.pseudo)):.0e}")
    model = fields(r, shells)
    cases = {"no core": fields(r, []), "rho core": (model[0], model[1], 0 * r), "rho + tau core": model, "exact core": fields(r, atom.core)}
    if program is generate.ONCVPSP:
        back = replay(external, name)
        if back:
            print(f"  PseudoDojo core read back: PP_LOCAL changes by {back[0]:.1e} Ry at most, excitation errors by {back[1]:.1e} Ha")
            dojo = generate.Atom(generate.runs_of(external, name, program) / "pseudodojo-core/ATOM_STATES").model
            cases["PseudoDojo rho core"] = (dojo, np.gradient(dojo, r), 0 * r)
    table(frozen_errors(atom, inp.states[inp.nc:], configurations(inp.element), cases, META[program.functional]), META[program.functional])


def table(errors, meta):
    print(f"  {meta}, frozen orbitals, meV: total / beyond PBE / nonlinear")
    row = lambda v: " /".join(f"{x:8.0f}" for x in v)                                                                        # noqa: E731
    for config, (ae, cases) in errors.items():
        print(f"    {config:12} {'all-electron value':20} {row(ae)}")
        for name, v in cases.items():
            print(f"    {'':12} {name:20} {row(v)}")
