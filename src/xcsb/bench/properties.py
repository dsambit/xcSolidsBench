"""Properties made of the energies of several records: lattice constant and bulk modulus from a curve over a, surface energy of a slab against its bulk,
adsorption energy over the height of the adsorbed atoms. Every function takes the records of run.py; only converged ones count, and energies are combined only
at one functional, cutoff and smearing."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from .cases import SYSTEMS
from .eos import EOSError, bm3_fit

J_PER_M2 = 2.1798723611e-18 / 5.29177210903e-11 ** 2          # 1 Ry/bohr^2
MEV = 13605.693123                                            # 1 Ry


def usable(records):
    return [r for r in records if r["status"] == "converged" and r["case"]["system"] in SYSTEMS and "geometry" in r["case"]]


def pseudo(case):
    """The set of pseudopotentials; records made before the sets had names are of SG15."""
    return case.get("pseudo", "sg15-1.2")


def curves(records, coordinate):
    """The converged records that differ in one number of the geometry only, sorted by it: [records], for two or more points."""
    groups = {}
    for r in usable(records):
        c = r["case"]
        if coordinate in c["geometry"]:
            fixed = {k: v for k, v in c["geometry"].items() if k != coordinate}
            key = repr((c["system"], c["functional"], c["ecut"], c["smearing"], pseudo(c), list(c["k"]), sorted(c["moments"].items()), c.get("fixed"), sorted(fixed.items())))
            groups.setdefault(key, {})[c["geometry"][coordinate]] = r
    return [[g[x] for x in sorted(g)] for g in groups.values() if len(g) > 1]


def static(r):
    """The energy (Ry) at zero width of the smearing: the free energy F = E - T S less half of -T S. F and E leave the value at zero width by the same amount in opposite directions,
    up to the fourth order in the width (Gaussian and Fermi-Dirac), for occupations that vary smoothly with it."""
    return r["energy_ry"] - r["energies"]["smearing"]                                   # Ry, and half of a number in Ha


def lattice(curve):
    """The third-order Birch-Murnaghan fit of a curve over a, with a0 (Angstrom), to the energies at zero width; None if the cell does not scale with a as a whole (a slab), an
    EOSError if there is no fit."""
    a = np.array([r["case"]["geometry"]["a"] for r in curve])
    V = np.array([abs(np.linalg.det(r["structure"]["lattice_bohr"])) for r in curve])
    if np.ptp(V / a ** 3) > 1e-8 * V[0] / a[0] ** 3:
        return None
    try:
        fit = bm3_fit(V, [static(r) for r in curve], guard=False)
    except EOSError as e:
        return e
    return fit | dict(a0=float((fit["V0_bohr3"] * a[0] ** 3 / V[0]) ** (1 / 3)))


def magnetizations(records):
    """[(records that differ in the fixed moment only, sorted by it; the moments M; the slopes dE/dM (mHa per Bohr magneton); the moment of zero slope, linear between
    two points, or None)], for two or more points. The zero is the free moment, without an energy difference of small numbers."""
    groups = {}
    for r in usable(records):
        c = r["case"]
        if c.get("fixed") is not None:
            groups.setdefault(repr(sorted((k, repr(v)) for k, v in c.items() if k not in ("fixed", "moments"))), {})[c["fixed"]] = r
    out = []
    for g in groups.values():
        if len(g) > 1:
            m = np.array(sorted(g))
            s = np.array([g[x]["slope_mha"] for x in m])
            i = np.flatnonzero((s[:-1] < 0) & (s[1:] >= 0))
            out.append(([g[x] for x in m], m, s, float(m[i[0]] - s[i[0]] * (m[i[0] + 1] - m[i[0]]) / (s[i[0] + 1] - s[i[0]])) if len(i) else None))
    return out


def part(records, whole, name):
    """The record of a part of a system at the same functional, cutoff, smearing and geometry: the one with the same k mesh or else the densest, and of
    several states the lowest; None if there is none."""
    c, found = whole["case"], []
    for r in usable(records):
        p = r["case"]
        if p["system"] == name and p.get("fixed") is None and pseudo(p) == pseudo(c) and all(p[k] == c[k] for k in ("functional", "ecut", "smearing")) and all(c["geometry"].get(g, x) == x for g, x in p["geometry"].items()):
            found.append(((list(p["k"]) != list(c["k"]), -np.prod(p["k"]), r["energy_ry"]), r))
    return min(found, key=lambda x: x[0])[1] if found else None


def excess(records, whole):
    """(energy (Ry) of a system minus that of its parts, the records of the parts), or None if a part has no record."""
    parts = {name: part(records, whole, name) for name in SYSTEMS[whole["case"]["system"]].parts}
    if not parts or None in parts.values():
        return None
    return whole["energy_ry"] - sum(n * parts[name]["energy_ry"] for name, n in SYSTEMS[whole["case"]["system"]].parts.items()), parts


def _area(r):
    A = np.array(r["structure"]["lattice_bohr"])
    return float(np.linalg.norm(np.cross(A[0], A[1])))


def surface_energies(records):
    """[(record of the slab, energy per area (J/m^2) of one face, the record of the bulk)]."""
    out = []
    for r in usable(records):
        s = SYSTEMS[r["case"]["system"]]
        found = excess(records, r) if s.units is None else None
        if found:
            out.append((r, found[0] / (2 * _area(r)) * J_PER_M2, *found[1].values()))
    return out


def thickness_fits(records):
    """[(records of slabs that differ in the number of layers only, surface energy (J/m^2), bulk energy per atom (Ry))] from the line E(n) = n E_bulk + 2 A gamma
    through three or more thicknesses: no bulk calculation enters, so no mismatch of k meshes."""
    groups = {}
    for r in usable(records):
        c, s = r["case"], SYSTEMS[r["case"]["system"]]
        if s.units is None and len(s.parts) == 1:
            (bulk, n), = s.parts.items()
            key = repr((bulk, c["functional"], c["ecut"], c["smearing"], pseudo(c), list(c["k"]), sorted(c["geometry"].items()), sorted(c["moments"].items())))
            groups.setdefault(key, {})[n] = r
    out = []
    for g in groups.values():
        if len(g) > 2:
            n = sorted(g)
            slope, rest = np.polyfit(n, [g[i]["energy_ry"] for i in n], 1)
            out.append(([g[i] for i in n], rest / (2 * _area(g[n[0]])) * J_PER_M2, slope))
    return out


def adsorption(records):
    """For every curve over h (one point is enough if the parts have records): dict(records, h (Angstrom), energy (meV per adsorbed unit), parts, minimum). The energy is
    against the parts, or, if one has no record (parts None), against the point with the largest h. minimum: (h, energy) of a cubic spline through four or
    more points, None if it lies at an end."""
    many = curves(records, "h")
    single = [[r] for r in usable(records) if "h" in r["case"]["geometry"] and not any(r is x for c in many for x in c)]
    out = []
    for curve in many + single:
        units, found = SYSTEMS[curve[0]["case"]["system"]].units, [excess(records, r) for r in curve]
        h, parts = np.array([r["case"]["geometry"]["h"] for r in curve]), None
        if all(found):
            e, parts = np.array([x[0] for x in found]) / units * MEV, found[0][1]
        elif len(curve) > 1:
            e = np.array([r["energy_ry"] - curve[-1]["energy_ry"] for r in curve]) / units * MEV
        else:
            continue
        i, minimum = int(np.argmin(e)), None
        if len(h) > 3 and 0 < i < len(h) - 1:
            m = minimize_scalar(CubicSpline(h, e), bounds=(h[i - 1], h[i + 1]), method="bounded", options=dict(xatol=1e-6))
            minimum = float(m.x), float(m.fun)
        out.append(dict(records=curve, h=h, energy=e, parts=parts, minimum=minimum))
    return out
