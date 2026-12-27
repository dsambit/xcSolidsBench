"""Text tables of the records of run.py and of the properties made of them (properties.py)."""
from __future__ import annotations

import glob
import json
import os

from . import properties as P


def records(folders):
    """(name, record) of every record in the folders, sorted by name within a folder."""
    return [(os.path.basename(path)[:-5], json.load(open(path))) for d in folders for path in sorted(glob.glob(os.path.join(d, "*.json")))]


def layout(rows, left=1):
    """Rows of texts as aligned columns, the first `left` ones flush left."""
    width = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) if i < left else c.rjust(w) for i, (c, w) in enumerate(zip(r, width))).rstrip() for r in rows)


def runs(named):
    rows = [("case", "status", "steps", "E/atom (Ry)", "moment", "|moment|", "residual", "full res.", "s/step", "scf (s)", "GB")]
    for name, r in named:
        if r["status"] == "failed":
            rows.append((name, "failed", "", r["error"].strip().splitlines()[-1][:60]) + ("",) * 7)
            continue
        steps = r["history"][1:] or r["history"]                         # the first step diagonalizes from random orbitals
        spin = r.get("nspin") == 2
        rows.append((name, r["status"], str(r["iterations"]), f"{r['energy_ry'] / r['atoms']:.8f}", f"{r['moment']:.3f}" if spin else "",
                     f"{r['absolute_moment']:.3f}" if spin else "", f"{r['history'][-1]['residual']:.1e}", f"{r['full_residual']:.1e}",
                     f"{sum(h['seconds'] for h in steps) / len(steps):.2f}", f"{r['seconds']:.0f}", "" if r["memory_gb"] is None else f"{r['memory_gb']:.1f}"))
    return layout(rows, 2)


def label(r, *without):
    """What identifies a record apart from the given numbers of its geometry."""
    c = r["case"]
    return " ".join([c["system"], c["functional"], f"{c['ecut']:g}", "k=" + "x".join(map(str, c["k"]))] + [f"{g}={x:g}" for g, x in c["geometry"].items() if g not in without]
                    + ([f"smearing={c['smearing']:g}"] if c["smearing"] != 0.01 else []))


def lattices(rs):
    rows = [("lattice constant and bulk modulus", "points", "a0 (A)", "B0 (GPa)", "B0'", "rms (mRy)", "note")]
    for curve in P.curves(rs, "a"):
        fit = P.lattice(curve)
        if fit is None:
            continue
        kernels = {r.get("kernel_from") for r in curve}
        if isinstance(fit, Exception):
            rows.append((label(curve[0], "a"), str(len(curve)), "", "", "", "", str(fit)))
            continue
        note = ([] if fit["v0_inner_two_thirds"] else ["minimum near the end of the curve"]) + ([] if fit["rms_ok"] else ["bad fit"])
        note += [f"{len(kernels)} gradient kernels"] if len(kernels) > 1 else []
        rows.append((label(curve[0], "a"), str(len(curve)), f"{fit['a0']:.4f}", f"{fit['B0_GPa']:.1f}", f"{fit['B0_prime']:.2f}", f"{1e3 * fit['rms_ry']:.4f}", "; ".join(note)))
    return layout(rows)


def surfaces(rs):
    rows = [("surface energy", "J/m^2", "bulk from")]
    rows += [(label(r), f"{e:.4f}", label(bulk)) for r, e, bulk in P.surface_energies(rs)]
    rows += [(label(slabs[0]) + " ... " + slabs[-1]["case"]["system"], f"{e:.4f}", f"the line through {len(slabs)} thicknesses") for slabs, e, _ in P.thickness_fits(rs)]
    return layout(rows)


def magnetizations(rs):
    out = []
    for curve, m, s, zero in P.magnetizations(rs):
        rows = [("M (mu_B)", "dE/dM (mHa/mu_B)")] + [(f"{x:.3f}", f"{y:.2f}") for x, y in zip(m, s)]
        out.append(f"fixed moment {label(curve[0])} {P.pseudo(curve[0]['case'])}\n{layout(rows, 0)}" + (f"\nzero slope at {zero:.3f} mu_B" if zero is not None else ""))
    return "\n\n".join(out)


def adsorptions(rs):
    out = []
    for x in P.adsorption(rs):
        against = "its parts: " + ", ".join(label(p) for p in x["parts"].values()) if x["parts"] else f"h = {x['h'][-1]:g} (no records of the parts)"
        rows = [("h (A)", "meV/unit")] + [(f"{h:.3f}", f"{e:.2f}") for h, e in zip(x["h"], x["energy"])]
        end = f"\nminimum: h = {x['minimum'][0]:.3f} A, {x['minimum'][1]:.2f} meV" if x["minimum"] else ""
        out.append(f"adsorption {label(x['records'][0], 'h')}\nagainst {against}\n{layout(rows, 0)}{end}")
    return "\n\n".join(out)


def table(folders) -> str:
    """The runs, then each property for which the folders hold the records."""
    named = records(folders)
    rs = [r for _, r in named]
    return "\n\n".join([runs(named)] + [t for t in (lattices(rs), surfaces(rs), magnetizations(rs), adsorptions(rs)) if "\n" in t])
