"""Text tables of the records of run.py."""
from __future__ import annotations

import glob
import json
import os

HEAD = ("case", "status", "steps", "E/atom (Ry)", "residual", "full res.", "s/step", "scf (s)", "GB")


def records(folders):
    """(name, record) of every record in the folders, sorted by name within a folder."""
    for d in folders:
        for path in sorted(glob.glob(os.path.join(d, "*.json"))):
            yield os.path.basename(path)[:-5], json.load(open(path))


def row(name, r):
    if r["status"] == "failed":
        return (name, "failed", "", r["error"].strip().splitlines()[-1][:60], "", "", "", "", "")
    steps = r["history"][1:] or r["history"]                             # the first step diagonalizes from random orbitals
    return (name, r["status"], str(r["iterations"]), f"{r['energy_ry'] / r['atoms']:.8f}", f"{r['history'][-1]['residual']:.1e}", f"{r['full_residual']:.1e}",
            f"{sum(h['seconds'] for h in steps) / len(steps):.2f}", f"{r['seconds']:.0f}", "" if r["memory_gb"] is None else f"{r['memory_gb']:.1f}")


def table(folders) -> str:
    rows = [HEAD] + [row(*x) for x in records(folders)]
    width = [max(len(r[i]) for r in rows) for i in range(len(HEAD))]
    return "\n".join("  ".join(c.ljust(w) if i < 2 else c.rjust(w) for i, (c, w) in enumerate(zip(r, width))).rstrip() for r in rows)
