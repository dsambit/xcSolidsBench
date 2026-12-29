"""Generation: sources, build, the two runs, the file.

Two programs, both in our fork of oncvpsp (GPL-3): oncvpsp itself for PBE, and METAPSP (folder metapsp/) for r2SCAN-reg, which is r2SCAN with
additive tolerances in the densities and in the denominators of alpha (metapsp/src/r2scanmod.F90). The fork (external/oncvpsp, branch xcsb,
cloned by hand) and the inputs of PseudoDojo's PBE table (fetched here; they carry no licence, so none of them is copied into this repository)
lie in a folder `external` outside this repository. Both are pinned.

The first run writes the reference atom's orbitals (ATOM_STATES), from which core.py makes the model core; the second one (icmod = 6) reads its
density and tau (MODEL_CORE) and unscreens with it. The orbitals of the core are added to the file afterwards (upf.py)."""
from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import core, output, upf

INPUTS = ("https://github.com/PseudoDojo/ONCVPSP-PBE-PDv0.4", "134d757178552b8228a43a848b0e53f232cdda84")

NOTE = """  Scalar-relativistic norm-conserving pseudopotential for r2SCAN-reg: r2SCAN (eta = 0.001) with additive tolerances.
  Per spin s: rho_s + 1e-10 bohr^-3 for rho_s and tau_s rho_s/(rho_s + 1e-10) for tau_s; in the denominators of alpha
  1e-8 Ha bohr^-3 per spin (exchange) and 1e-7 Ha bohr^-3 per spin (correlation) are added to the uniform gas tau.
  Generator: METAPSP 1.0.2 (D. R. Hamann, Phys. Rev. B 88, 085117 (2013)) as changed in the folder metapsp/ of
  github.com/dsambit/oncvpsp-xcsb, commit {commit}.
  The core correction is made of pseudo core orbitals (PP_CORE_ORBITALS); PP_NLCC and PP_TAUMOD are their density and tau.
  Input: {source}"""
DOJO = """{} of PseudoDojo's PBE table (van Setten et al., Comput. Phys. Commun. 226, 39 (2018)),
  {}
  Changes to it: {}"""
OWN = """our own (xcSolidsBench, set r2SCAN-reg_sr_ultra_stringent), {}"""


@dataclass(frozen=True)
class Program:
    name: str                       # folder of the build and of the runs
    functional: str
    commit: str                     # of the fork
    source: str                     # folder of its CMakeLists.txt in the fork
    target: str                     # and that of the program
    options: tuple                  # for cmake
    icmod: int                      # model core of the first run
    hints: tuple                    # (file, pattern) of the plane-wave cutoffs in Ha: low, normal, high


ONCVPSP = Program("oncvpsp", "PBE", "cc2c22a3ef3ad966d093131c91c5b3360e4928b7", ".", "oncvpspsr", ("-DONCVPSP_WITH_Libxc=OFF", "-DONCVPSP_WITH_TOML=OFF"), 0,
                  ("ONCVPSPPSML", r'cutoff_hint_low="\s*(\d+).*?cutoff_hint_normal="\s*(\d+).*?cutoff_hint_high="\s*(\d+)'))
METAPSP = Program("metapsp", "r2SCAN-reg", "1f933d09774b0ed7dedbc3ac34237623300d7cf3", "metapsp", "oncvpspmx", (), 5,
                  ("output", r"Cutoff hints.*?high\s+(\S+)\s+(\S+)\s+(\S+)"))

# Changes to the PseudoDojo inputs, {functional: {input: {quantity: {l: value}}}}; quantities: Input.PLACES.
# PBE: the inputs were made for oncvpsp 3; with version 4 they give an s ghost below the valence states (Al -2.2 Ha, Si -2.7 Ha).
# r2SCAN-reg: `debl` against ghosts below the valence states (Al s, Pb p) and to move an s level below 3 Ha, which the PBE files have as well, above
# it (the others); the local part where the projectors have no debl to change (Cd: s ghost at -203 Ha; La: s level at 2.9 Ha) and, for Li, against
# errors of the d scattering (0.16 below 1 Ha).
R2SCAN_REG = {"Al": {"debl": {0: 4.5}}, "In-d": {"debl": {0: 5.5}}, "Sn-d": {"debl": {0: 4.0}}, "Sb-d": {"debl": {0: 6.0}}, "Tl-d": {"debl": {0: 4.5}},
              "Pb-d": {"debl": {0: 3.5, 1: 5.0}}, "Bi-d": {"debl": {0: 4.0}}, "Po-d": {"debl": {0: 4.5}}, "Rn-d": {"debl": {0: 4.5}},
              "Li-s": {"local": {"rc": 0.95}}, "Cd-sp": {"local": {"dvloc0": 1.5}}, "La-sp": {"local": {"dvloc0": 3.0}}}
CHANGES = {"PBE": {"Al": {"debl": {0: 4.0}}, "Si": {"debl": {0: 3.3}}},
           "r2SCAN-reg": R2SCAN_REG}



# The set `ultra_stringent`: our own inputs, for magnetism. A 3d shell has no core shell of its l, so its pseudo orbital is smooth inside a radius that holds much of
# the shell, and the model core stands for 2s and 2p orbitals that overlap with it: both change the exchange energy of the spin polarization. Here the shells
# next to the open one are in the valence and the radii are small.
@dataclass(frozen=True)
class Own:
    """An input of our own: the shells (n, l, electrons), core first, and per l the core radius, qcut, the number of projectors (as many as valence shells of that l; at
    least 2) and debl. The local part is a polynomial inside `local`."""
    Z: int
    core: tuple
    valence: tuple
    rc: tuple
    qcut: tuple
    nproj: tuple
    debl: tuple
    local: float
    low: float = -12.0                                                          # Ha: start of the logarithmic derivatives, below the deepest valence shell

    def text(self, element: str) -> str:
        shells, ls = self.core + self.valence, range(len(self.rc))
        return "\n".join([f"{element} {self.Z} {len(self.core)} {len(self.valence)} 4 upf", *(f"{n} {l} {float(f)}" for n, l, f in shells),
                          f"{len(self.rc) - 1}", *(f"{l} {self.rc[l]} 0.0 4 8 {self.qcut[l]}" for l in ls), f"4 5 {self.local} 0.0",
                          *(f"{l} {self.nproj[l]} {self.debl[l]}" for l in ls),
                          "3 4.0 1.5" if self.core else "0 0.0", f"{self.low} 12.0 0.02", "6.0 0.01", "0"]) + "\n"


def _metal(Z: int, d: int, s: int) -> Own:
    """A 3d metal with 2s 2p 3s 3p 3d 4s in the valence: the radii of iron times 26/Z, its qcuts times Z/26."""
    c = lambda x: round(x * 26 / Z, 3)                                                                                      # noqa: E731
    return Own(Z, ((1, 0, 2),), ((2, 0, 2), (2, 1, 6), (3, 0, 2), (3, 1, 6), (3, 2, d), (4, 0, s)), (c(0.65), c(0.65), c(0.95)),
               tuple(round(x * Z / 26, 2) for x in (23, 25, 16.5)), (3, 2, 2), (3.0, 3.0, 1.0), c(0.65), -80.0)


ULTRA_STRINGENT = {"C-1s": Own(6, (), ((1, 0, 2), (2, 0, 2), (2, 1, 2)), (0.8, 1.0), (16.0, 12.0), (2, 2), (4.0, 1.5), 0.6),
        "N-1s": Own(7, (), ((1, 0, 2), (2, 0, 2), (2, 1, 3)), (0.7, 0.8), (18.0, 14.0), (2, 2), (4.0, 1.5), 0.6),
        **{f"{element}-2s2p": _metal(Z, d, s) for element, Z, d, s in (("Ti", 22, 2, 2), ("V", 23, 3, 2), ("Cr", 24, 5, 1), ("Mn", 25, 5, 2), ("Fe", 26, 6, 2),
                                                                       ("Co", 27, 7, 2), ("Ni", 28, 8, 2))}}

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
def executable(external: Path, program: Program) -> Path:
    """The program of its pinned commit (built if it is not there)."""
    root = external / "pseudopotentials" / f"{program.name}-{program.commit[:10]}"
    exe = root / "build/bin" / ("oncvpsp.x" if program is ONCVPSP else "oncvpspmx.x")
    if not exe.exists():
        (root / "src").mkdir(parents=True, exist_ok=True)
        archive = root / "src.tar"
        _run("git", "-C", external / "oncvpsp", "archive", "-o", archive, program.commit)
        _run("tar", "-xf", archive, "-C", root / "src")
        _run("cmake", "-S", root / "src" / program.source, "-B", root / "build", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_Fortran_COMPILER=gfortran",
             *program.options)
        _run("cmake", "--build", root / "build", "-j4", "--target", program.target)
    return exe


def dojo(external: Path, path: str) -> str:
    """The text of a file of PseudoDojo's PBE table at the pinned commit."""
    url, commit = INPUTS
    root = external / "pseudodojo-pbe-0.4"
    if not root.exists():
        _run("git", "init", "-q", root)
        _run("git", "-C", root, "fetch", "-q", "--depth", "1", url, commit)
    return _run("git", "-C", root, "show", f"{commit}:{path}")


def input_text(external: Path, name: str) -> str:
    """The PseudoDojo input `name` (Al, Al-sp, Fe-sp, ...), or our own one of the set `ultra_stringent`."""
    element = name.split("-")[0]
    return ULTRA_STRINGENT[name].text(element) if name in ULTRA_STRINGENT else dojo(external, f"{element}/{name}.in")


def table(external: Path, which: str) -> list[str]:
    """The names of the inputs of PseudoDojo's table `standard` or `stringent` (the harder one), or of our own table `ultra_stringent`."""
    if which == "ultra_stringent":
        return list(ULTRA_STRINGENT)
    return [Path(x).stem for x in dojo(external, f"{which}.txt").split()]


# ------------------------------------------------------------------------------------------------------------------------- input
class Input:
    """An oncvpsp input as its lines without comments, with the places of the lines that are changed."""
    # quantity: (first line after that of lmax, column), one line per l; that of the local part, after them, has no l
    PLACES = {"rc": (0, 1), "ep": (0, 2), "qcut": (0, 5), "nproj": (1, 1), "debl": (1, 2)}
    LOCAL = {"lpopt": 1, "rc": 2, "dvloc0": 3}

    def __init__(self, text: str):
        self.lines = [ln.split() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        self.element, self.nc, self.nv = self.lines[0][0], int(self.lines[0][2]), int(self.lines[0][3])
        self.states = [(int(n), int(l), float(f)) for n, l, f in (x[:3] for x in self.lines[1:1 + self.nc + self.nv])]
        self._l = 1 + self.nc + self.nv                                        # lmax; then lmax + 1 lines, the local part, lmax + 1 lines, icmod
        self.lmax = int(self.lines[self._l][0])
        self._local, self._icmod = self._l + self.lmax + 2, self._l + 2 * self.lmax + 4
        self.lines[0][5] = "upf"
        self.lines = self.lines[:self._icmod + 3] + [["0"]]                    # icmod, log derivatives, grid; no test configurations

    def change(self, changes):
        for what, values in changes.items():
            for l, value in values.items():
                if what == "local":
                    self.lines[self._local][self.LOCAL[l]] = str(value)
                else:
                    block, column = self.PLACES[what]
                    self.lines[(self._l + 1, self._local + 1)[block] + l][column] = str(value)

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
            lines[self._icmod] = [str(icmod), "0.0"] if icmod != 5 else ["5", "3.0", "0.5"]                    # METAPSP's own defaults for 5
        return "\n".join(" ".join(ln) for ln in lines) + "\n"


def pseudodojo_input(external: Path, name: str, program: Program) -> Input:
    inp = Input(input_text(external, name))
    inp.change(CHANGES[program.functional].get(name, {}))
    if program is ONCVPSP:                                                      # METAPSP has no test configurations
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
        self.model = d[1 + 2 * (nc + 2 * nv)] / (4 * np.pi)


def run(exe: Path, text: str, folder: Path, program: Program) -> tuple[str, Atom, tuple]:
    """(output, reference atom, plane-wave cutoffs in Ha: the hints low, normal, high)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "input").write_text(text)
    (folder / "SR").write_text("SR\n")                                         # METAPSP: scalar-relativistic
    with open(folder / "input") as stdin:
        out = subprocess.run([str(exe)], stdin=stdin, cwd=folder, capture_output=True, text=True).stdout
    (folder / "output").write_text(out)
    if "END_PSP" not in out:
        raise RuntimeError(f"{program.name} failed, see {folder / 'output'}:\n" + "\n".join(x for x in out.splitlines() if "ERROR" in x))
    return out, Atom(folder / "ATOM_STATES"), tuple(map(float, re.search(program.hints[1], (folder / program.hints[0]).read_text(), re.S).groups()))


def write_model_core(folder: Path, r, rho, tau, r_m):
    """MODEL_CORE for a run with icmod = 6 (4 pi rho and 4 pi tau on oncvpsp's grid; oncvpsp reads the first one only)."""
    np.savetxt(folder / "MODEL_CORE", np.array([r, 4 * np.pi * rho, 4 * np.pi * tau]).T, fmt="%25.16e", header=f"{len(r)} {r_m:.16e}", comments="")


def runs_of(external: Path, name: str, program: Program) -> Path:
    return external / "pseudopotentials/runs" / program.functional / name


@dataclass
class Result:
    """The run a file is made of: input, its output, the reference atom, the cutoffs (Ha), the core orbitals."""
    inp: Input
    out: str
    atom: Atom
    hints: tuple
    orbitals: list

    @property
    def e_cut(self):
        return self.hints[1]


def make(external: Path, name: str, program: Program) -> Result:
    """The two runs. They stay in external/pseudopotentials/runs/<functional>/<name>."""
    exe, inp, runs = executable(external, program), pseudodojo_input(external, name, program), runs_of(external, name, program)
    out, atom, hints = run(exe, inp.text(icmod=program.icmod if inp.nc else 0), runs / "atom", program)
    orbitals = []
    if inp.nc:
        orbitals = core.model_core(atom.r, atom.core, atom.n, atom.rc[0], np.sqrt(2 * hints[1]))
    if orbitals:
        final, shells = runs / "final", core.shells_at(orbitals, atom.r)
        final.mkdir(parents=True, exist_ok=True)
        write_model_core(final, atom.r, core.density(shells), core.tau(atom.r, shells), orbitals[0].r_m)
        out, atom, _ = run(exe, inp.text(icmod=6), final, program)
    elif inp.nc:                                                                # no core shell reaches the matching radius: no core correction
        out, atom, hints = run(exe, inp.text(icmod=0), runs / "final", program)
    return Result(inp, out, atom, hints, orbitals)


def generate(external: Path, name: str, folder: Path, program: Program) -> tuple[dict, Result]:
    """Make folder/<name>.upf; the manifest entry and the run."""
    x = make(external, name, program)
    if any(ratio is None for _, _, ratio in output.ghosts(x.out)):
        raise RuntimeError(f"{name}: bound ghost state, see {runs_of(external, name, program)}")
    date = _run("git", "-C", external / "oncvpsp", "log", "-1", "--format=%cd", "--date=format:%y%m%d", program.commit).strip()
    text = upf.finish(x.out[x.out.index("<UPF"):x.out.index("</UPF>")] + "</UPF>\n", date, x.orbitals, x.atom)
    upf.check_long_range(text)
    upf.check_projectors(text)
    file, changed = "generate.ULTRA_STRINGENT" if name in ULTRA_STRINGENT else f"{x.inp.element}/{name}.in", CHANGES[program.functional].get(name, {})
    if program is METAPSP:
        source = OWN.format(ULTRA_STRINGENT[name]) if name in ULTRA_STRINGENT else DOJO.format(file, " ".join(INPUTS), changed or "none")
        text = upf.without_input(text, NOTE.format(commit=program.commit, source=source))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.upf").write_text(text)
    sha = lambda t: hashlib.sha256(t.encode()).hexdigest()                                                                  # noqa: E731
    entry = {"file": f"{name}.upf", "Z": int(float(x.inp.lines[0][1])), "sha256": sha(text), "z_valence": sum(f for _, _, f in x.inp.states[x.inp.nc:]), "e_cut_Ha": x.e_cut, "e_cut_hints_Ha": x.hints,
            "core_cutoffs_Ha": [round(float(e), 1) for e in core.kinetic_cutoffs(x.orbitals, output.HINTS)],
            "r_m": round(x.orbitals[0].r_m, 6) if x.orbitals else None, "core_shells": [f"{o.n}{'spdf'[o.l]}" for o in x.orbitals],
            "input": {"file": file, "sha256": sha(input_text(external, name)), "changes": changed}}
    return entry | output.quality(x.out), x
