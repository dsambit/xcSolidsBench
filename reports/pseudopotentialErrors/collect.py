"""data.json of the report: every test of the PBE pseudopotentials with model core (xcsb.pseudopotentials) and, for comparison, of SG15.

    python collect.py            needs external/ beside this repository (oncvpsp fork, PseudoDojo inputs) and pseudo/sg15-1.2/

The SG15 files hold no wave functions: these are made again with our oncvpsp from the input printed in each file, and `density_off` says how
far the density of the valence atom is from the file's."""
import json
import re
from pathlib import Path

import numpy as np

from xcsb.pseudopotentials import core, generate, output, upf, validate

REPO = Path(__file__).resolve().parents[2]
EXT, SG15 = REPO.parent / "external", REPO / "pseudo/sg15-1.2"
NAMES = ["Al", "Al-sp", "Mg", "Si", "O", "Fe-sp", "Ni-sp", "H", "He"]
CODE = generate.ONCVPSP
KEYS = ["total", "beyond", "nonlinear"]


def errors(atom, inp, cases):
    """{configuration: {"all-electron": ..., case: ...}}, each {total, beyond, nonlinear} in meV."""
    e = validate.frozen_errors(atom, inp.states[inp.nc:], validate.configurations(inp.element), cases)
    return {k: {n: dict(zip(KEYS, map(float, v))) for n, v in ({"all-electron": ae} | c).items()} for k, (ae, c) in e.items()}


def ours(name):
    exe, inp, runs = generate.executable(EXT, CODE), generate.pseudodojo_input(EXT, name, CODE), generate.runs_of(EXT, name, CODE)
    out, atom, (_, e_cut, _) = generate.run(exe, inp.text(icmod=0), runs / "atom", CODE)
    rec = dict(z=sum(f for _, _, f in inp.states[inp.nc:]), e_cut=e_cut, r_c=atom.rc, debl=generate.CHANGES["PBE"].get(name, {}).get("debl", {}))
    names, r = list(generate.CONFIGURATIONS.get(inp.element, {})), atom.r
    exc = lambda o: [dict(state=c, ae_ev=ae * 27.211386, error_mev=x * validate.MEV) for c, (ae, x) in zip(names, output.excitations(o))]    # noqa: E731
    rec["excitations"] = {"no core": exc(out)}
    orbitals = core.model_core(r, atom.core, atom.n, atom.rc[0], np.sqrt(2 * e_cut)) if inp.nc else []
    if orbitals:
        folder = runs / "final"
        folder.mkdir(exist_ok=True)
        shells = core.shells_at(orbitals, r)
        generate.write_model_core(folder, r, core.density(shells), core.tau(r, shells), orbitals[0].r_m)
        out, _, _ = generate.run(exe, inp.text(icmod=6), folder, CODE)
        rec["excitations"]["rho + tau core"] = exc(out)
        model = validate.fields(r, shells)
        cases = {"no core": validate.fields(r, []), "rho core": (model[0], model[1], 0 * r), "rho + tau core": model, "exact core": validate.fields(r, atom.core)}
        if inp.lines[inp._icmod][0] != "0":
            o, a, _ = generate.run(exe, inp.text(), runs / "pseudodojo-core", CODE)
            cases["PseudoDojo rho core"] = (a.model, np.gradient(a.model, r), 0 * r)
            rec["excitations"]["PseudoDojo rho core"] = exc(o)
        rec["r2scan"] = errors(atom, inp, cases)
        at = np.linspace(0, 6, 601)
        cut = lambda f: float(np.abs(core.band_limited(r, atom.w, f, 2 * np.sqrt(2 * e_cut), at) - np.interp(at, r, f)).max())           # noqa: E731
        rec["band_limit"] = {"core rho": cut(model[0]), "core tau": cut(model[2]), "valence rho": cut(core.density(atom.pseudo)),
                             "valence tau": cut(core.tau(r, atom.pseudo))}
        rec["core_shells"], rec["r_m"] = [f"{o.n}{'spdf'[o.l]}" for o in orbitals], orbitals[0].r_m
        if name == "Al":
            on = np.searchsorted(r, np.linspace(0.01, 4, 200))
            t = {"r": r, "ae_core_rho": core.density(atom.core), "ae_core_tau": core.tau(r, atom.core), "core_rho": model[0], "core_tau": model[2],
                 "valence_rho": core.density(atom.pseudo), "valence_tau": core.tau(r, atom.pseudo)}
            rec["radial"] = {k: v[on].tolist() for k, v in t.items()}
    rec["ghosts"] = [dict(l=l, energy=e, bound=ratio is None) for l, e, ratio in output.ghosts(out)]
    rec["log_derivatives"] = output.log_derivatives(out)
    return rec


def sg15(element):
    t = (SG15 / f"{element}_ONCV_PBE-1.2.upf").read_text()
    inp = generate.Input(re.search(r"<PP_INPUTFILE>(.*?)</PP_INPUTFILE>", t, re.S).group(1))
    _, a, _ = generate.run(generate.executable(EXT, CODE), inp.text(), generate.runs_of(EXT, f"sg15-{element}", CODE), CODE)
    x, f = upf.data(t, "PP_R"), upf.data(t, "PP_RHOATOM")
    off = float(np.trapezoid(np.abs(f - np.interp(x, a.r, 4 * np.pi * a.r ** 2 * core.density(a.pseudo))), x))
    return dict(z=sum(f for _, _, f in inp.states[inp.nc:]), density_off=off, r2scan=errors(a, inp, {"SG15": validate.fields(a.r, [])}))


if __name__ == "__main__":
    d = dict(oncvpsp=CODE.commit, inputs=generate.INPUTS, ours={n: ours(n) for n in NAMES}, sg15={e: sg15(e) for e in ("Al", "Mg", "Si", "O", "Fe", "Ni")})
    (Path(__file__).parent / "data.json").write_text(json.dumps(d, indent=1) + "\n")
