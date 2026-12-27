"""Generation with oncvpsp: sources, build, the two runs, the file.

The sources lie in a folder `external` outside this repository: our fork of oncvpsp (GPL-3; external/oncvpsp, branch xcsb, made by hand) and the
inputs of PseudoDojo's PBE table (fetched here; they carry no licence, so none of them is copied into this repository). Both are pinned.

The first run writes the reference atom's orbitals (ATOM_STATES), from which core.py makes the model core; the second one (icmod = 6) reads its
density (MODEL_CORE) and unscreens with it. tau and the orbitals of the core are added to the file afterwards (upf.py)."""
from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

import numpy as np

from . import core, upf

FORK = "cc2c22a3ef3ad966d093131c91c5b3360e4928b7"
INPUTS = ("https://github.com/PseudoDojo/ONCVPSP-PBE-PDv0.4", "134d757178552b8228a43a848b0e53f232cdda84")

# Changes to the PseudoDojo inputs, which were made for oncvpsp 3: with version 4 they give an s ghost below the valence states (Al -2.2 Ha,
# Si -2.7 Ha). {input: {l: energy of the second projector above the first (debl)}}
DEBL = {"Al": {0: 4.0}, "Si": {0: 3.3}}

# Valence configurations for the tests of transferability: occupations that differ from the reference atom's
CONFIGURATIONS = {
    "Mg": {"3s1": {(3, 0): 1}},
    "Al": {"3s2": {(3, 1): 0}, "3s1 3p2": {(3, 0): 1, (3, 1): 2}},
    "Si": {"3s2 3p1": {(3, 1): 1}, "3s1 3p3": {(3, 0): 1, (3, 1): 3}},
    "O": {"2s2 2p3": {(2, 1): 3}, "2s1 2p5": {(2, 0): 1, (2, 1): 5}},
    "Fe": {"3d7 4s1": {(3, 2): 7, (4, 0): 1}, "3d6 4s1": {(4, 0): 1}},
    "Ni": {"3d9 4s1": {(3, 2): 9, (4, 0): 1}, "3d8 4s1": {(4, 0): 1}},
    "H": {"1s0.5": {(1, 0): 0.5}},
    "He": {"1s1": {(1, 0): 1}},
}


def _run(*cmd, **kw):
    return subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True, **kw).stdout


# ------------------------------------------------------------------------------------------------------------- sources and build
def program(external: Path) -> Path:
    """oncvpsp.x of the pinned commit (built if it is not there)."""
    root = external / "pseudopotentials" / f"oncvpsp-{FORK[:10]}"
    exe = root / "build/bin/oncvpsp.x"
    if not exe.exists():
        (root / "src").mkdir(parents=True, exist_ok=True)
        archive = root / "src.tar"
        _run("git", "-C", external / "oncvpsp", "archive", "-o", archive, FORK)
        _run("tar", "-xf", archive, "-C", root / "src")
        _run("cmake", "-S", root / "src", "-B", root / "build", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_Fortran_COMPILER=gfortran",
             "-DONCVPSP_WITH_Libxc=OFF", "-DONCVPSP_WITH_TOML=OFF")
        _run("cmake", "--build", root / "build", "-j4", "--target", "oncvpspsr")
    return exe


def input_text(external: Path, name: str) -> str:
    """The PseudoDojo input `name` (Al, Al-sp, Fe-sp, ...) from the pinned commit."""
    url, commit = INPUTS
    root = external / "pseudodojo-pbe-0.4"
    if not root.exists():
        _run("git", "init", "-q", root)
        _run("git", "-C", root, "fetch", "-q", "--depth", "1", url, commit)
    return _run("git", "-C", root, "show", f"{commit}:{name.split('-')[0]}/{name}.in")


# ------------------------------------------------------------------------------------------------------------------------- input
class Input:
    """An oncvpsp input as its lines without comments, with the places of the lines that are changed."""

    def __init__(self, text: str):
        self.lines = [ln.split() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        self.element, self.nc, self.nv = self.lines[0][0], int(self.lines[0][2]), int(self.lines[0][3])
        self.states = [(int(n), int(l), float(f)) for n, l, f in (x[:3] for x in self.lines[1:1 + self.nc + self.nv])]
        self._l = 1 + self.nc + self.nv                                        # lmax; then lmax + 1 lines, the local part, lmax + 1 lines, icmod
        self.lmax = int(self.lines[self._l][0])
        self._debl, self._icmod = self._l + self.lmax + 3, self._l + 2 * self.lmax + 4
        self.lines[0][5] = "upf"
        self.lines = self.lines[:self._icmod + 3] + [["0"]]                    # icmod, log derivatives, grid; no test configurations

    def configurations(self, configs):
        val = self.states[self.nc:]
        for occ in configs:
            new = [(n, l, occ.get((n, l), f)) for n, l, f in val]
            new = [x for x in new if x[2] > 0]
            self.lines += [[str(len(new))]] + [[str(v) for v in x] for x in new]
        self.lines[self._icmod + 3] = [str(len(configs))]

    def text(self, icmod=None) -> str:
        lines = list(self.lines)
        if icmod is not None:
            lines[self._icmod] = [str(icmod), "0.0"]
        return "\n".join(" ".join(ln) for ln in lines) + "\n"


def pseudodojo_input(external: Path, name: str) -> Input:
    inp = Input(input_text(external, name))
    for l, e in DEBL.get(name, {}).items():
        inp.lines[inp._debl + l][2] = str(e)
    inp.configurations(list(CONFIGURATIONS.get(inp.element, {}).values()))
    return inp


# --------------------------------------------------------------------------------------------------------------------------- runs
class Atom:
    """The reference atom: grid r, weights w (4 pi r^2 dr), shells (core, valence, pseudo valence), core radii, model density of the run."""

    def __init__(self, path: Path):
        lines = path.read_text().split("\n")
        head = lines[0].split()
        m, nc, nv = map(int, head[:3])
        self.rc = tuple(map(float, head[3:]))                                  # the smallest and the largest core radius
        q = [(int(a), int(b), float(f)) for a, b, f in (ln.split() for ln in lines[1:1 + nc + nv])]
        d = np.array(" ".join(lines[1 + nc + nv:]).split(), float).reshape(m, -1).T
        self.r = r = d[0]
        self.w = 4 * np.pi * r ** 3 * np.log(r[1] / r[0])
        shell = lambda k, l, f: (l, f, d[k] / r, (d[k + 1] - d[k] / r) / r)                                       # noqa: E731  R = u/r
        ae = [shell(1 + 2 * i, q[i][1], q[i][2]) for i in range(nc + nv)]
        self.core, self.valence = ae[:nc], ae[nc:]
        self.pseudo = [shell(1 + 2 * (nc + nv + i), q[nc + i][1], q[nc + i][2]) for i in range(nv)]
        self.n = [x[0] for x in q]
        self.model = d[-1] / (4 * np.pi)


def run(exe: Path, text: str, folder: Path) -> tuple[str, Atom, float]:
    """(output, reference atom, plane-wave cutoff in Ha: oncvpsp's 'normal' hint)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "input").write_text(text)
    out = subprocess.run([str(exe)], input=text, cwd=folder, capture_output=True, text=True).stdout
    (folder / "output").write_text(out)
    if "END_PSP" not in out:
        raise RuntimeError(f"oncvpsp failed, see {folder / 'output'}:\n" + "\n".join(x for x in out.splitlines() if "ERROR" in x))
    if "GHOST(-)" in out:
        raise RuntimeError(f"bound ghost state, see {folder / 'output'}")
    hint = re.search(r'cutoff_hint_normal="\s*(\d+)', (folder / "ONCVPSPPSML").read_text())
    return out, Atom(folder / "ATOM_STATES"), float(hint.group(1))


def write_model_core(folder: Path, r, rho, r_m):
    """MODEL_CORE for a run with icmod = 6 (4 pi rho on oncvpsp's grid)."""
    np.savetxt(folder / "MODEL_CORE", np.array([r, 4 * np.pi * rho]).T, fmt="%25.16e", header=f"{len(r)} {r_m:.16e}", comments="")


def generate(external: Path, name: str, folder: Path) -> dict:
    """Make folder/<name>.upf; the manifest entry. The runs stay in external/pseudopotentials/runs/<name>."""
    exe, inp, runs = program(external), pseudodojo_input(external, name), external / "pseudopotentials/runs" / name
    out, atom, e_cut = run(exe, inp.text(icmod=0), runs / "atom")
    entry = {"file": f"{name}.upf", "z_valence": sum(f for _, _, f in inp.states[inp.nc:]), "e_cut_Ha": e_cut, "r_m": None, "core_shells": []}
    orbitals = []
    if inp.nc:
        orbitals = core.model_core(atom.r, atom.core, atom.n, atom.rc[0], np.sqrt(2 * e_cut))
        final = runs / "final"
        final.mkdir(parents=True, exist_ok=True)
        write_model_core(final, atom.r, core.density(core.shells_at(orbitals, atom.r)), orbitals[0].r_m)
        out, atom, _ = run(exe, inp.text(icmod=6), final)
        entry.update(r_m=round(orbitals[0].r_m, 6), core_shells=[f"{o.n}{'spdf'[o.l]}" for o in orbitals])
    date = _run("git", "-C", external / "oncvpsp", "log", "-1", "--format=%cd", "--date=format:%y%m%d", FORK).strip()
    text = upf.finish(out[out.index("<UPF"):out.index("</UPF>")] + "</UPF>\n", date, orbitals, atom)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / entry["file"]).write_text(text)
    sha = lambda t: hashlib.sha256(t.encode()).hexdigest()                                                                  # noqa: E731
    return entry | {"input": {"file": f"{inp.element}/{name}.in", "sha256": sha(input_text(external, name)), "debl": DEBL.get(name, {})},
                    "sha256": sha(text)}
