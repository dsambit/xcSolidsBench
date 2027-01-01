"""The systems of the bench, and one calculation as one line of text, on the command line and in list files:

    SYSTEM FUNCTIONAL ECUT [a=4.05] [k=10x10x10] [moments=Ni:0.8] [fixed=0.6] [smearing=0.01] [pseudo=r2SCAN-reg_sr] [tol=1e-6] [maxiter=60] [ratio=4] [seed=0] [symmetry=1] [bands=GX,GL]

SYSTEM: a name of SYSTEMS; FUNCTIONAL: a name known to nonlocalxcpw.functionals; ECUT: cutoff of the orbitals in Ry. The geometry of a system is set by
its own numbers (Angstrom): a, the lattice constant; vacuum, the distance between the outermost metal planes of neighbouring slabs; h, the height of the adsorbed
atoms above the outermost plane. k: Gamma-centred mesh. moments: starting moments (Bohr magnetons) by atom label, LABEL:M,LABEL:M, for a spin-polarized
calculation, or none for one without spin. fixed: the moment of the cell held fixed at this value, with a Fermi level per spin; the record then has
dE/dM = (mu_up - mu_down)/2 (slope_mha). What is not given is the system's own. smearing: Gaussian width in Ry, 0: whole occupations; pseudo: the set of
pseudopotentials (xcsb.pseudo); tol: residual of the potential in Ha; ratio: cutoff of the grid of density and functional
over ECUT, at least 4; seed: of the random orbitals of the start; symmetry: 0: the density may have less than the nuclei; bands: lines through the Brillouin zone of a cubic crystal (POINTS), for the band energies at the
self-consistent density and potential and the gap.

A number of the geometry can be a list, a=3.9,4.0,4.1, or a range START:STOP:NUMBER, a=3.9:4.1:5. The line is then a curve: its points are computed one after
the other with the gradient kernel fitted in the first one."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..data import read
from ..pseudo import STANDARD
from . import structures as st

A = st.BOHR_PER_ANGSTROM


@dataclass(frozen=True)
class System:
    build: Callable                                    # geometry (Angstrom) -> Structure
    geometry: dict                                     # the defaults
    kmesh: tuple
    moments: dict = field(default_factory=dict)        # starting moment per label; empty: no spin polarization
    parts: dict = field(default_factory=dict)          # {system: number}: the energy of the cell is compared with that of its parts,
    units: int | None = None                           # per adsorbed unit; None: per area of the two faces of a slab


def _cubic(build, elements, a, kmesh, moments=None):
    return System(lambda a: build(*elements, a * A), dict(a=a), kmesh, moments or {})


def _slab(el, a, layers):
    return System(lambda a, vacuum: st.fcc111_slab(el, a * A, layers, vacuum * A), dict(a=a, vacuum=12.0), (10, 10, 1), parts={el: layers})


def _xe_cu(a, vacuum, h):
    """Xe above a Cu atom of the (sqrt3 x sqrt3)R30 cell, on both faces. Seven layers: the outermost ones lie above the middle one, so that a threefold axis
    goes through both Xe (with five it does not, and the cell has twice the k-points)."""
    return st.on_both_faces(st.fcc111_slab("Cu", a * A, 7, vacuum * A, root3=True), [("Xe", 0, h * A)], "Xe-Cu111x7")


def _graphene_ni(a, vacuum, h):
    """Graphene in the lattice of the (1 x 1) cell, on both faces: one C above a Ni atom, one above the fcc hollow (over the third layer)."""
    return st.on_both_faces(st.fcc111_slab("Ni", a * A, 5, vacuum * A), [("C", 0, h * A), ("C", 2, h * A)], "C2-Ni111x5")


METAL, INSULATOR = (12, 12, 12), (8, 8, 8)
NI = {"Ni": 0.8, "C": 0.0}

# The bulk crystals of data/solids.csv. Lattice constants: measured value minus zero-point expansion (sources in the files of data/); BeTe: measured; Al, Li, Pt: the round values of
# the project's first runs.
def _crystal(name, x):
    s = read("Sol62").get(name)
    a = {"Al": 4.05, "Li": 3.45, "Pt": 3.92}.get(name) or (round(float(s["exp"]) - float(s["pbe_zpe"]) + float(s["pbe"]), 4) if s else float(read("SCBG15")[name]["a"]))
    mesh = (10, 10, 10) if name in ("Al", "Li", "Pt") else INSULATOR if x["group"] == "semiconductor-ionic" else METAL
    return _cubic(getattr(st, x["structure"]), x["elements"].split(), a, mesh, {k: float(m) for k, m in [x["moments"].split(":")]} if x["moments"] else None)


def _atom(el):
    """A free atom in an orthorhombic cell with the sides box, box + 1 A, box + 2 A. Its density has the eight operations of the box (DESIGN.md, Free atoms)."""
    return System(lambda box: st.atom(el, np.array([box, box + 1, box + 2]) * A), dict(box=14.0), (1, 1, 1))


SYSTEMS = {
    **{name: _crystal(name, x) for name, x in read("solids").items()},
    **{f"{el}-atom": _atom(el) for el in read("atoms")},
    "Co": System(lambda a, c: st.hcp("Co", a * A, c * A), dict(a=2.507, c=4.069), (12, 12, 8), {"Co": 1.8}),          # measured, room temperature
    **{f"{m}O-AF2": System(lambda a, m=m: st.rocksalt_afm2(m, "O", a * A), dict(a=a), (8, 8, 8), {f"{m}1": x, f"{m}2": -x})           # measured, as in data/magnetic.csv
       for m, a, x in (("Mn", 4.445, 4.6), ("Fe", 4.334, 3.6), ("Co", 4.254, 2.6), ("Ni", 4.171, 1.7))},
    "CuO-AF1": System(lambda a, b, c, beta, y: st.tenorite(a * A, b * A, c * A, np.radians(beta), y), dict(a=4.684, b=3.423, c=5.129, beta=99.54, y=0.4184), (4, 8, 4), {"Cu1": 0.8, "Cu2": -0.8}),
    **{f"{el}111x{n}": _slab(el, a, n) for el, a in dict(Al=4.05, Pt=3.92, Cu=3.596).items() for n in (3, 5, 7, 9, 11)},
    # physisorption: adsorbed atoms on both faces; the slab, the free layer and the free atom are the parts
    "Xe-Cu111": System(_xe_cu, dict(a=3.596, vacuum=25.0, h=3.6), (6, 6, 1), parts={"Cu111r3x7": 1, "Xe": 2}, units=2),
    "Cu111r3x7": System(lambda a, vacuum: st.fcc111_slab("Cu", a * A, 7, vacuum * A, root3=True), dict(a=3.596, vacuum=25.0), (6, 6, 1)),
    "Xe": System(lambda box: st.box("Xe", ["Xe"], [[0, 0, 0]], box * A), dict(box=12.0), (1, 1, 1)),
    "OH-4H2O": System(lambda box: st.hydroxyl_in_water(box * A), dict(box=11.0), (1, 1, 1), {"O1": 1.0, "O": 0.0, "H": 0.0}),                    # a shared electron's test case; timings
    "Gr-Ni111": System(_graphene_ni, dict(a=3.507, vacuum=22.0, h=2.1), (12, 12, 1), NI, parts={"Ni111x5": 1, "graphene-Ni": 2}, units=4),
    **{f"Ni111x{n}": System(lambda a, vacuum, n=n: st.fcc111_slab("Ni", a * A, n, vacuum * A), dict(a=3.507, vacuum=22.0), (12, 12, 1), {"Ni": 0.8}, parts={"Ni": n}) for n in (5, 11)},
    "graphene-Ni": System(lambda a, vacuum: st.honeycomb("C", a * A / np.sqrt(2), vacuum * A), dict(a=3.507, vacuum=22.0), (12, 12, 1)),
}


POINTS = dict(G=(0, 0, 0), X=(1, 0, 0), L=(0.5, 0.5, 0.5), W=(1, 0.5, 0), K=(0.75, 0.75, 0))           # of the face-centred cubic Brillouin zone, units of 2 pi / a


@dataclass(frozen=True)
class Case:
    system: str
    functional: str
    ecut: float                        # Ry
    geometry: dict = field(default_factory=dict)         # Angstrom; what is left out is the system's own
    k: tuple | None = None
    moments: dict | None = None        # by label; {}: without spin; None: the system's own
    smearing: float = 0.01             # Ry
    pseudo: str = STANDARD             # the set of pseudopotentials
    tol: float = 1e-6                  # Ha
    maxiter: int = 60
    ratio: float = 4.0                 # cutoff of the density's grid over ecut
    fixed: float | None = None         # the moment of the cell (Bohr magnetons), held fixed
    seed: int = 0                      # of the random orbitals of the start
    symmetry: int = 1                  # 0: the density may have less symmetry than the nuclei
    bands: str = ""                    # lines between POINTS

    def __post_init__(self):
        if self.system not in SYSTEMS:
            raise KeyError(f"no system {self.system!r}; known: {', '.join(SYSTEMS)}")
        s = SYSTEMS[self.system]
        for what, given in (("geometry", self.geometry), ("moments", self.moments or {})):
            known = s.geometry if what == "geometry" else dict.fromkeys(s.build(**s.geometry).labels)
            if set(given) - set(known):
                raise KeyError(f"{self.system} has no {what} {', '.join(sorted(set(given) - set(known)))}; it has {', '.join(known)}")
        object.__setattr__(self, "geometry", s.geometry | self.geometry)
        object.__setattr__(self, "k", tuple(self.k or s.kmesh))
        object.__setattr__(self, "moments", dict(s.moments if self.moments is None else self.moments))
        self.lines

    @property
    def structure(self) -> st.Structure:
        return SYSTEMS[self.system].build(**self.geometry)

    @property
    def lines(self) -> list:
        """[(start, end)] of the lines of `bands`, in units of 2 pi / a, a the cubic lattice constant."""
        if not self.bands:
            return []
        if "a" not in self.geometry or set(self.bands) - set(POINTS) - {","} or any(len(x) != 2 for x in self.bands.split(",")):
            raise ValueError(f"bands={self.bands}: pairs of the points {', '.join(POINTS)} of a cubic crystal")
        return [(POINTS[a], POINTS[b]) for a, b in self.bands.split(",")]

    @property
    def name(self) -> str:
        """The name of the record: system, functional, cutoff, and what differs from the defaults."""
        s, d = SYSTEMS[self.system], type(self)
        more = [(f"{g}{x:.6g}", x != s.geometry[g]) for g, x in self.geometry.items()]
        more += [("k" + "x".join(map(str, self.k)), self.k != s.kmesh),
                 ("-".join(["moments"] + [f"{lab}{m:g}" for lab, m in self.moments.items()]) if self.moments else "nospin", self.moments != s.moments),
                 (f"smearing{self.smearing:g}", self.smearing != d.smearing), (self.pseudo, self.pseudo != d.pseudo), (f"tol{self.tol:g}", self.tol != d.tol), (f"maxiter{self.maxiter}", self.maxiter != d.maxiter),
                 (f"ratio{self.ratio:g}", self.ratio != d.ratio), (f"seed{self.seed}", self.seed != d.seed), (f"symmetry{self.symmetry}", self.symmetry != d.symmetry), (f"bands-{self.bands.replace(',', '-')}", self.bands != d.bands),
                 ("" if self.fixed is None else f"fixed{self.fixed:g}", self.fixed is not None)]
        return "_".join([self.system, self.functional, f"{self.ecut:g}"] + [t for t, on in more if on])


def _values(text):
    if ":" in text:
        start, stop, n = text.split(":")
        return [round(float(x), 6) for x in np.linspace(float(start), float(stop), int(n))]
    return [float(x) for x in text.split(",")]


READ = dict(k=lambda t: tuple(int(n) for n in t.split("x")), smearing=float, pseudo=str, tol=float, maxiter=int, fixed=float, ratio=float, seed=int, symmetry=int, bands=str,
            moments=lambda t: {} if t == "none" else {lab: float(m) for lab, m in (x.split(":") for x in t.split(","))})


def parse(line: str) -> list[Case]:
    """The cases of one line: one, or the points of a curve."""
    try:
        system, functional, ecut, *options = line.split()
        given = dict(o.split("=") for o in options)
        numbers = {key: _values(value) for key, value in given.items() if key not in READ}
        scanned = [key for key, values in numbers.items() if len(values) > 1]
        if len(scanned) > 1:
            raise ValueError(f"one list per line, not {' and '.join(scanned)}")
        case = Case(system, functional, float(ecut), {key: values[0] for key, values in numbers.items()}, **{key: READ[key](v) for key, v in given.items() if key in READ})
        if len(case.k) != 3:
            raise ValueError("k needs three numbers")
        return [dataclasses.replace(case, geometry=case.geometry | {scanned[0]: x}) for x in numbers[scanned[0]]] if scanned else [case]
    except (ValueError, KeyError) as e:
        raise ValueError(f"case {line!r}: {e}") from None


def read_list(path) -> list[list[Case]]:
    """The cases of a file, line by line; empty lines and what follows a # are left out."""
    lines = [line.split("#")[0].strip() for line in open(path)]
    return [parse(line) for line in lines if line]
