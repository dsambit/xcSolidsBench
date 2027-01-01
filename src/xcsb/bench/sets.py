"""The sets of crystals with reference values: their cases, and the tables of the errors. A set is the files of data/; what is here is the same for all solids.

    LC20             lattice constants, 20 solids
    Sol62            lattice constants, 62 solids
    Sol62-cohesive   cohesive energies of the same solids, from the same energy curves and the free atoms
    SCBG15           band gaps, 15 semiconductors
    magnetic         magnetic moments of Fe, Co, Ni, V, Pd and of MnO, FeO, CoO, NiO, CuO with their antiferromagnetic order

Reference values are those of a static lattice. Only the functional's name is an argument, besides the numerical settings (Settings), which have one value for all solids and can be
changed to test the convergence; the records of other settings have other names and are never mixed (DESIGN.md, Sec. 3, Sets)."""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass

import numpy as np

from .. import pseudo as ps
from ..data import read
from . import properties as P
from .cases import SYSTEMS, Case
from .structures import BOHR_PER_ANGSTROM
from .tables import layout, records

EV = 13.605693123                                    # 1 Ry
SCHEMES = ("lda", "pbe", "pbesol", "m06l", "scan", "hse06")
PUBLISHED = {"PBE": ("pbe", "pbe_zhang"), "r2SCAN-reg": ("r2scan",)}          # the columns of the files with a functional's values per solid


@dataclass(frozen=True)
class Set:
    kind: str                            # lattice, cohesive, gap or moment
    unit: str
    reference: callable                  # a row of numbers -> the reference value of the static lattice; None: measured ranges, which are shown as they are
    digits: int


SETS = {
    "LC20": Set("lattice", "A", lambda r: r["reference"], 4),
    "Sol62": Set("lattice", "A", lambda r: r["exp"] - (r["pbe_zpe"] - r["pbe"]), 4),
    "Sol62-cohesive": Set("cohesive", "eV/atom", lambda r: r["exp"] + np.mean([r[x] - r[f"{x}_zpe"] for x in SCHEMES]), 3),
    "SCBG15": Set("gap", "eV", lambda r: r["reference"], 3),
    "magnetic": Set("moment", "Bohr magnetons per metal atom", None, 3),
}


@dataclass(frozen=True)
class Settings:
    """ecut, k: factors on the cutoff and on the number of k-points per direction; span, points: of the energy curve, from (1 - span) to (1 + span) times the static lattice constant
    of Sol62; box: the shortest side of the atoms' cell (Angstrom); pseudo: one set of pseudopotentials for all elements; None: that of each element in data/atoms.csv."""
    ecut: float = 1.0
    k: float = 1.0
    span: float = 0.05
    points: int = 7
    box: float = 14.0
    pseudo: str | None = None


DK = {"metal": 0.08, "carbide-nitride": 0.08, "semiconductor-ionic": 0.17}                       # 1/bohr: the largest distance of two k-points along a reciprocal axis
SMEARING = 0.01                          # Ry, Gaussian; the energies are extrapolated to zero width (properties.static)
GAP_SMEARING = 0.001                     # Ry: occupations of a semiconductor also where the gap is small


def numbers(name):
    """{solid: {column: number}} of a set's file; an empty field is nan."""
    return {s: {k: float(v) if v else np.nan for k, v in r.items()} for s, r in read(name).items()}


def references(name):
    return {s: float(SETS[name].reference(r)) for s, r in numbers(name).items()}


def family(elements, settings):
    """The first set of pseudopotentials that has the file chosen for every one of the elements; ps.LADDER has them all."""
    if settings.pseudo:
        return settings.pseudo
    want = [ps.choice(e) for e in elements]
    return next(f for f in (*ps.SETS, ps.LADDER) if all(ps.entry(e, f) == ps.entry(e, w) for e, w in zip(elements, want)))


def cutoff(elements, pseudo, settings):
    """The largest of the cutoffs that the manifests recommend for the elements (valence orbitals and model core), in steps of 20 Ry, so that solids share their atoms."""
    return 20.0 * np.ceil(settings.ecut * max(2 * ps.entry(e, pseudo)["e_cut_recommended_Ha"] for e in elements) / 20)


def mesh(lattice, group, settings):
    """An even number of k-points along each reciprocal axis."""
    b = np.linalg.norm(2 * np.pi * np.linalg.inv(lattice).T, axis=1).round(9)
    return tuple(2 * int(np.ceil(settings.k * x / DK[group] / 2)) for x in b)


SEMICORE = "r2SCAN-reg_sr_ultra_stringent"                  # for the moments: 2s and 2p of V to Ni in the valence, whose polarization energy of the free atom is right; the other elements: standard


def moment_cases(functional, settings, only):
    """{solid: [the case of every starting moment]} of data/magnetic.csv; the metal's labels ending in 2 start with the opposite moment."""
    out = {}
    for solid, x in read("magnetic").items():
        if only and solid not in only:
            continue
        geometry = {k: float(v) for k, v in (g.split("=") for g in x["geometry"].split())}
        s = SYSTEMS[x["system"]].build(**geometry)
        pseudo = settings.pseudo or SEMICORE
        metal = [label for label in s.species if s.elements[label] != "O"]
        out[solid] = [Case(x["system"], functional, cutoff(set(s.elements.values()), pseudo, settings), geometry, k=mesh(s.lattice, "metal", settings), smearing=SMEARING, pseudo=pseudo,
                           moments={label: -m if label.endswith("2") else m for label in metal} if m else {}) for m in map(float, x["starts"].split())]
    return out


def atoms(elements, functional, ecut, pseudo, settings):
    """The cases of the free atoms, each a line of its own: every moment of data/atoms.csv, and for an open p or d shell several starts."""
    out = []
    for e in elements:
        x = read("atoms")[e]
        for m in map(float, x["moments"].split()):
            out += [[Case(f"{e}-atom", functional, ecut, dict(box=settings.box), moments={e: m} if m else {}, fixed=m or None, smearing=0.0, pseudo=pseudo, seed=i)]
                    for i in range(int(x["starts"]) if m else 1)]
    return out


def cases(name, functional, settings=Settings(), only=()):
    """{solid: (the cases of its energy curve or its one case, [the lines of its atoms])}."""
    unknown = set(only) - set(read(name))
    if unknown:
        raise ValueError(f"{name} has no {', '.join(sorted(unknown))}; it has {', '.join(read(name))}")
    if SETS[name].kind == "moment":
        return {solid: ([], [[c] for c in starts]) for solid, starts in moment_cases(functional, settings, only).items()}
    s, ref, out = SETS[name], references(name), {}
    for solid in (x for x in ref if not only or x in only):
        elements = list(dict.fromkeys(read("solids")[solid]["elements"].split()))
        pseudo = family(elements, settings)
        ecut = cutoff(elements, pseudo, settings)
        a = float(read(name)[solid]["a"]) if s.kind == "gap" else references("Sol62")[solid]                   # one curve for all sets that have the solid
        base = Case(solid, functional, ecut, dict(a=a), k=mesh(SYSTEMS[solid].build(a=a).lattice, read("solids")[solid]["group"], settings), smearing=SMEARING, pseudo=pseudo)
        if s.kind == "gap":
            out[solid] = [dataclasses.replace(base, smearing=GAP_SMEARING, bands="GX,GL")], []
            continue
        curve = [dataclasses.replace(base, geometry=dict(a=round(a * x, 5))) for x in np.linspace(1 - settings.span, 1 + settings.span, settings.points)]
        out[solid] = curve, atoms(elements, functional, ecut, pseudo, settings) if s.kind == "cohesive" else []
    return out


def lines(name, functional, settings=Settings(), only=()):
    """The lines for run.run: atoms that solids share once."""
    found = cases(name, functional, settings, only).values()
    return [curve for curve, _ in found if curve] + list({line[0].name: line for _, free in found for line in free}.values())


def atom(element, lines, have):
    """(energy (Ry) of the lowest converged state or None, [(case, energy or None)]) of the free atom from the records."""
    found = [(c, have.get(c.name)) for (c,) in lines if c.system == f"{element}-atom"]
    energies = [(c, r["energy_ry"] if r and r["status"] == "converged" else None) for c, r in found]
    return min((e for _, e in energies if e is not None), default=None), energies


def value(name, solid, curve, free, have):
    """(value or None, note) of one solid from the records `have` {name: record}."""
    rs = [have.get(c.name) for c in curve]
    bad = [c.name for c, r in zip(curve, rs) if r is None or r["status"] != "converged"]
    if SETS[name].kind == "gap":
        return (None, "no record") if bad else (rs[0]["bands"]["gap_ev"], "" if rs[0]["bands"]["gap_ev"] > 0 else "bands overlap")
    if len(curve) - len(bad) < 5:
        return None, f"{len(bad)} of {len(curve)} points missing"
    fit = P.lattice([r for r in rs if r is not None and r["status"] == "converged"])
    if isinstance(fit, Exception):
        return None, str(fit)
    notes = [f"{len(bad)} of {len(curve)} points missing"] * bool(bad) + ["minimum near the end of the curve"] * (not fit["v0_inner_two_thirds"]) + [f"rms {1e3 * fit['rms_ry']:.3f} mRy"] * (not fit["rms_ok"])
    if SETS[name].kind == "lattice":
        return fit["a0"], "; ".join(notes)
    elements = read("solids")[solid]["elements"].split()
    elements *= rs[0]["atoms"] // len(elements) if rs[0] else len(curve[0].structure.labels) // len(elements)
    energies = {e: atom(e, free, have)[0] for e in elements}
    missing = [e for e, x in energies.items() if x is None]
    if missing:
        return None, f"no converged atom {', '.join(missing)}"
    return (sum(energies[e] for e in elements) - fit["E0_ry"]) / len(elements) * EV, "; ".join(notes)


def _errors(x, ref):
    d, r = np.array(x), np.array(ref)
    return [f"{d.mean():+.3f}", f"{abs(d).mean():.3f}", f"{100 * (abs(d) / abs(r)).mean():.2f}"]


def moment_table(functional, settings, have):
    """One row per solid: the converged start of the lowest energy. total, absolute: the integrals of m and |m| over the cell per metal atom; local: in the two spheres of data/spheres.csv, mean
    of |moment| over the metal atoms. starts: the energies above the lowest one (meV per metal atom), with the absolute moment that each one ended with."""
    rows, published = [("moments (Bohr magnetons per metal atom)", "measured", *(c for c in PUBLISHED.get(functional, ()) if c in ("pbe", "r2scan")), *(["pbe_bader"] * (functional == "PBE")),
                        "total", "absolute", "local", "radii (bohr)", "starts: E - E(lowest) (meV), absolute moment")], read("magnetic")
    columns = rows[0][2:-5]
    for solid, (_, starts) in cases("magnetic", functional, settings).items():
        found = [(c, have.get(c.name)) for (c,) in starts]
        metal = lambda c: sum(c.structure.elements[x] != "O" for x in c.structure.labels)                                                        # noqa: E731
        good = [(r["energy_ry"], c, r) for c, r in found if r and r["status"] == "converged"]
        known = (solid, published[solid]["measured"], *(published[solid][c] for c in columns))
        if not good:
            rows.append(known + ("", "", "", "", "; ".join("no record" if r is None else r["status"] for _, r in found)))
            continue
        low, c, r = min(good, key=lambda x: x[0])
        n, spheres = metal(c), [x["spheres"] for x in r.get("local_moments", []) if c.structure.elements[x["label"]] != "O"]
        local = {a: np.mean([abs(x[a]) for x in spheres]) for a in spheres[0]} if spheres else {}
        text = "  ".join(f"{max(c.moments.values(), default=0):g}: " + ("no record" if r is None else r["status"] if r["status"] != "converged" else
                         f"{1e3 * EV * (r['energy_ry'] - low) / n:.2f}, {(r['absolute_moment'] or 0) / n:.3f}") for c, r in found)
        rows.append(known + (f"{abs(r['moment'] or 0) / n:.3f}", f"{(r['absolute_moment'] or 0) / n:.3f}", " ".join(f"{x:.3f}" for x in local.values()), " ".join(local), text))
    return f"{functional}\n" + layout([(*r[:-1], r[-1].ljust(max(len(x[-1]) for x in rows))) for r in rows])


def table(name, folders, functionals=(), settings=Settings()):
    """Every solid and the mean errors, per functional; without functionals: those of the records."""
    have = {n: r for n, r in records(folders)}
    functionals = functionals or sorted({r["case"]["functional"] for r in have.values() if "case" in r})
    if SETS[name].kind == "moment":
        return "\n\n\n".join(moment_table(f, settings, have) for f in functionals)
    s, ref, rows_of = SETS[name], references(name), numbers(name)
    groups, out = {k: v["group"] for k, v in read("solids").items()}, []
    for f in functionals:
        published = [c for c in PUBLISHED.get(f, ()) if c in next(iter(rows_of.values()))]
        show = lambda x, sign="": "" if x is None or np.isnan(x) else f"{x:{sign}.{s.digits}f}"                                                    # noqa: E731
        rows, errors, atoms_seen = [(f"{name} ({s.unit})", "reference", f, "error", "%", *[f"{f} - {c}" for c in published], "note")], {}, {}
        for solid, (curve, free) in cases(name, f, settings).items():
            x, note = value(name, solid, curve, free, have)
            atoms_seen.update({c.name: c for (c,) in free})
            if x is None:
                rows.append((solid, show(ref[solid]), "", "", "", *[""] * len(published), note))
                continue
            errors[solid] = x - ref[solid], ref[solid], [x - rows_of[solid][c] for c in published]
            rows.append((solid, show(ref[solid]), show(x), show(errors[solid][0], "+"), f"{100 * errors[solid][0] / ref[solid]:+.2f}", *[show(d, "+") for d in errors[solid][2]], note))
        text = layout(rows)
        if errors:
            means, parts = [("", "solids", "ME", "MAE", "MARE (%)")], {"all": list(errors)}
            parts |= {g: [x for x in errors if groups[x] == g] for g in dict.fromkeys(groups.values())} if s.kind != "gap" else {}
            means += [(g, str(len(x)), *_errors([errors[i][0] for i in x], [errors[i][1] for i in x])) for g, x in parts.items() if x]
            for i, c in enumerate(published):
                x = [k for k, e in errors.items() if not np.isnan(e[2][i])]
                means += [(f"against {c}", str(len(x)), *_errors([errors[k][2][i] for k in x], [rows_of[k][c] for k in x]))] if x else []
            text += "\n\n" + layout(means)
        if atoms_seen:
            text += "\n\n" + _starts(atoms_seen.values(), have)
        out.append(text)
    return "\n\n\n".join(out)


def _starts(free, have):
    """The free atoms: every start, its energy above the lowest one of the element (eV)."""
    groups, rows = {}, [("free atom", "moment", "E (Ry)", "starts: E - E(lowest) (eV)")]
    for c in free:
        groups.setdefault((c.system, c.ecut, c.pseudo), []).append(c)
    for (system, ecut, pseudo), cs in groups.items():
        energies = [(c, have[c.name]) for c in cs if c.name in have]
        good = [(r["energy_ry"], c) for c, r in energies if r["status"] == "converged"]
        if energies:
            low = min(good, key=lambda x: x[0]) if good else (None, None)
            text = "  ".join(f"M={c.fixed or 0:g}: " + (f"{(r['energy_ry'] - low[0]) * EV:.4f}" if r["status"] == "converged" else r["status"]) for c, r in energies)
            rows.append((f"{system} {ecut:g} {pseudo}", f"{low[1].fixed or 0:g}" if good else "", f"{low[0]:.6f}" if good else "", text))
    return layout([(a, b, c, d.ljust(max(len(r[3]) for r in rows))) for a, b, c, d in rows])


def settings_of(arguments):
    """Settings from the numbers given on the command line."""
    return Settings(**{f.name: getattr(arguments, f.name) for f in dataclasses.fields(Settings) if getattr(arguments, f.name, None) is not None})
