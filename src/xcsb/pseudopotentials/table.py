"""The README of a set of pseudopotentials, from its manifest."""
from __future__ import annotations

HEAD = """# {set}: {family}

{count} files. Functional {functional} (definition: `{program}/README.md`); table written by `python -m xcsb.pseudopotentials` of xcSolidsBench from `MANIFEST.json`, which holds the checksums.
Made with {program} at commit {fork} of this repository from {origin}.
The core correction is made of pseudo core orbitals: density `PP_NLCC`, kinetic energy density `PP_TAUMOD`, orbitals `PP_CORE_ORBITALS`.

- z: valence charge; core shells: those in the model core (deeper shells do not reach the matching radius r_m, in bohr).
- E_cut: plane-wave cutoffs in Ha for errors of about 1e-4, 3e-5 and 1e-5 Ha per electron of the wave functions of the projectors.
- E_cut core: the cutoffs at which the kinetic energy per electron of the model core orbitals has the same errors. Where they are the larger ones the model
  core sets the cutoff. dE: error of E_xc of the atom (meV) when the core orbitals are cut at the middle E_cut.
- cutoff: the recommended one in Ry, twice the larger of the two middle values: it covers the valence orbitals and the model core.
- spin, ion: errors (meV) of E_xc with the orbitals of the reference atom frozen, with the all-electron value in parentheses. spin: all open shells
  fully polarized. ion: one electron less in the outermost shell, the part nonlinear in the occupation.
- scattering: largest difference of the arctangent of the logarithmic derivative from the all-electron atom's for l = 0, 1, 2, 3, between -1 and 1 Ha
  and between 1 and 3 Ha. A channel without a projector (mostly f) is described by the local potential alone.
- extra levels: energies (Ha) below 6 Ha of localized levels the all-electron atom does not have. No file has one below its bound states.
- changes: to the PseudoDojo input; debl_l: energy of the second projector above the first; local: radius or offset of the local potential.

| file | z | core shells | r_m | E_cut | E_cut core | cutoff | dE | spin | ion | scattering -1..1 | scattering 1..3 | extra levels | changes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
"""


def recommended(e: dict) -> float:
    """The cutoff (Ha) that covers the valence orbitals and the model core: the larger of the two cutoffs for 3e-5 Ha per electron."""
    return max(e["e_cut_hints_Ha"][1], e["core_cutoffs_Ha"][1])


def _changes(c):
    return ", ".join(f"{q}_{'spdf'[int(k)]} {v:g}" if q != "local" else f"local {k} {v:g}" for q, d in c.items() for k, v in d.items())


def readme(name: str, functional: str, manifest: dict) -> str:
    rows = []
    for e in sorted(manifest["files"].values(), key=lambda e: e["Z"]):
        ld = [" ".join(f"{w[i]:.2f}" for _, w in sorted(e["log_derivative_errors"].items())) for i in (0, 1)]
        levels = ", ".join(f"{'spdf'[l]} {x:.1f}" for l, x, _ in sorted(e["ghosts"], key=lambda g: g[1]))
        test = [f"{v[1]:.0f} ({v[0]:.0f})" if (v := e["atom_tests_meV"].get(k)) else "" for k in ("spin", "ion")]
        rows.append([e["file"], f"{e['z_valence']:g}", " ".join(e["core_shells"]), f"{e['r_m']:.2f}" if e["r_m"] else "",
                     *(" / ".join(f"{x:.0f}" for x in e[k]) if e["r_m"] or k[0] == "e" else "" for k in ("e_cut_hints_Ha", "core_cutoffs_Ha")), f"{2 * recommended(e):.0f}",
                     f"{e['core_cut_meV']:.1f}" if e["r_m"] else "", *test, *ld, levels, _changes(e["input"]["changes"])])
    origin = "inputs of our own (`xcsb.pseudopotentials.generate.ULTRA_STRINGENT`)" if manifest["table"] == "ultra_stringent" else \
        f"the inputs of PseudoDojo's PBE table ({manifest['table']}, `{manifest['inputs']}`), which are not included"
    head = HEAD.format(set=name, functional=functional, count=len(rows), origin=origin, **{k: manifest[k] for k in ("family", "program", "fork")})
    return head + _lines(rows)


def _lines(rows):
    return "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"


COMPARED = """
## Against the standard set

The other {rest} elements have the files of `{set}`, not copied here. Each pair is standard / this set.
E_cut and E_cut core (Ha): the middle ones; cutoff (Ry): the recommended one. dE, spin, ion (meV) as above. Moved: the tests whose
error changes by more than the standard file's own error. Core first: the files whose model core needs a larger cutoff than their projectors; there the core radius matters and not harder projectors.

| element | files | E_cut | E_cut core | cutoff | dE | spin: all-electron | errors | ion: all-electron | errors | moved | core first |
|---|---|---|---|---|---|---|---|---|---|---|---|
"""


def pairs(standard: dict, stringent: dict) -> list[tuple[str, dict, dict]]:
    """[(element, entry of the standard set, entry of the stringent set)]."""
    by = {n.split("-")[0]: e for n, e in standard["files"].items()}
    return [(n.split("-")[0], by[n.split("-")[0]], e) for n, e in sorted(stringent["files"].items(), key=lambda x: x[1]["Z"])]


def moved(a: dict, b: dict) -> list[str]:
    a, b = a["atom_tests_meV"], b["atom_tests_meV"]
    return [k for k in ("spin", "ion") if k in a and abs(b[k][1] - a[k][1]) > abs(a[k][1])]


def core_first(e: dict) -> bool:
    return recommended(e) > e["e_cut_hints_Ha"][1]


def compared(standard: dict, stringent: dict) -> str:
    rows = []
    for element, a, b in pairs(standard, stringent):
        two = lambda f: f"{f(a)} / {f(b)}"                                                                                   # noqa: E731
        tests = [(f"{a['atom_tests_meV'][k][0]:.0f}", two(lambda e: f"{e['atom_tests_meV'][k][1]:.1f}")) if k in a["atom_tests_meV"] else ("", "")
                 for k in ("spin", "ion")]
        rows.append([element, two(lambda e: e["file"][:-4]), two(lambda e: f"{e['e_cut_hints_Ha'][1]:.0f}"), two(lambda e: f"{e['core_cutoffs_Ha'][1]:.0f}"),
                     two(lambda e: f"{2 * recommended(e):.0f}"),
                     two(lambda e: f"{e['core_cut_meV']:.1f}"), *tests[0], *tests[1], ", ".join(moved(a, b)),
                     ", ".join(k for k, e in (("standard", a), ("stringent", b)) if core_first(e))])
    return COMPARED.format(rest=len(stringent["rest"]["names"]), set=stringent["rest"]["set"]) + _lines(rows)
