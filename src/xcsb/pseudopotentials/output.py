"""What the programs print: ghosts, log derivatives, errors of the states and of the test configurations."""
from __future__ import annotations

import re

import numpy as np

WINDOWS = (-1, 1), (1, 3), (3, 5)              # Ha, for the log derivatives
GHOSTS_TO = 6.0
HINTS = 1e-4, 10 ** -4.5, 1e-5                 # errors of the kinetic energy per electron (Ha) at the cutoff hints low, normal, high


def ghosts(out: str) -> list[tuple[int, float, float | None]]:
    """[(l, energy in Ha, <r>/r_c)] of the levels the all-electron atom does not have; None for <r>/r_c: below its bound states, GHOST(-)."""
    rows = [x.split() for x in out.splitlines() if "GHOST(" in x]
    return [(int(x[0]), float(x[1]), None) if "GHOST(-)" in x[-1] else (int(x[0]), float(x[2]), float(x[1])) for x in rows]


def log_derivatives(out: str, windows=WINDOWS) -> dict:
    """{l: largest |atan difference| all-electron - pseudo in each energy window (Ha)}."""
    d = np.array([x.split()[1:] for x in out.splitlines() if re.match(r"! +\d", x)], float)
    diff = (d[:, 2] - d[:, 3] + np.pi / 2) % np.pi - np.pi / 2
    return {int(l): [float(np.abs(diff[(d[:, 0] == l) & (d[:, 1] > a) & (d[:, 1] < b)]).max()) for a, b in windows] for l in np.unique(d[:, 0])}


def diagnostics(out: str) -> list[tuple[int, float, float, float, float]]:
    """[(l, energy, error of the energy, norm - 1, slope - 1)] of the states the projectors were made for."""
    part = out[out.index("Diagnostic tests using"):out.index("Testing for bound ghosts")]
    rows = [[float(v) for v in x.split()] for x in part.splitlines() if re.match(r" +\d+ +\d+\.\d+ ", x)]
    return [(int(x[0]), x[3], x[4], x[5] - 1, x[6] - 1) for x in rows]


def excitations(out: str) -> list[tuple[float, float]]:
    """[(all-electron excitation energy, error of the pseudo atom)] of the test configurations after the reference one, Ha."""
    num = lambda s: float(s.replace("D", "E"))                                                                               # noqa: E731
    ae = [num(x) for x in re.findall(r"AE_tst=\s*\S+\s+dif=\s*(\S+)", out)]
    return list(zip(ae, [-num(x) for x in re.findall(r"PSP excitation error=\s*(\S+)", out)]))[1:]


def quality(out: str) -> dict:
    """The entries of the manifest: ghosts below GHOSTS_TO Ha, log-derivative errors in WINDOWS, the largest errors of the states of the projectors."""
    states = np.abs([x[2:] for x in diagnostics(out)]).max(0)
    return {"ghosts": [[l, round(e, 3), x and round(x, 2)] for l, e, x in ghosts(out) if e < GHOSTS_TO],
            "log_derivative_errors": {str(l): [round(x, 3) for x in w] for l, w in log_derivatives(out).items()},
            "state_errors": dict(zip(("energy_Ha", "norm", "slope"), [float(f"{x:.1e}") for x in states]))}
