"""The systems of the bench, and one calculation as one line of text, on the command line and in list files:

    SYSTEM FUNCTIONAL ECUT [a=4.05] [k=10x10x10] [moments=Ni:0.8] [fixed=0.6] [smearing=0.01] [pseudo=r2SCAN-reg_sr] [tol=1e-6] [maxiter=60] [ratio=4]

SYSTEM: a name of SYSTEMS; FUNCTIONAL: a name known to nonlocalxcpw.functionals; ECUT: cutoff of the orbitals in Ry. The geometry of a system is set by
its own numbers (Angstrom): a, the lattice constant; vacuum, the distance between the outermost metal planes of neighbouring slabs; h, the height of the adsorbed
atoms above the outermost plane. k: Gamma-centred mesh. moments: starting moments (Bohr magnetons) by atom label, LABEL:M,LABEL:M, for a spin-polarized
calculation, or none for one without spin. fixed: the moment of the cell held fixed at this value, with a Fermi level per spin; the record then has
dE/dM = (mu_up - mu_down)/2 (slope_mha). What is not given is the system's own. smearing: Gaussian width in Ry; pseudo: the set of
pseudopotentials (xcsb.pseudo); tol: residual of the potential in Ha; ratio: cutoff of the grid of density and functional
over ECUT, at least 4.

A number of the geometry can be a list, a=3.9,4.0,4.1, or a range START:STOP:NUMBER, a=3.9:4.1:5. The line is then a curve: its points are computed one after
the other with the gradient kernel fitted in the first one."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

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

# Lattice constants of the bulk crystals: measured value minus zero-point expansion (PBE with minus without zero-point energy), Zhang, Reilly, Tkatchenko,
# Scheffler, New J. Phys. 20, 063020 (2018), supplementary Tables II and III; Al, Li, Pt: the round values of the project's first runs.
SYSTEMS = {
    **{el: _cubic(st.fcc, (el,), a, (10, 10, 10)) for el, a in dict(Al=4.05, Pt=3.92).items()},
    **{el: _cubic(st.bcc, (el,), a, (10, 10, 10)) for el, a in dict(Li=3.45).items()},
    **{el: _cubic(st.fcc, (el,), a, METAL) for el, a in dict(Ca=5.554, Sr=6.040, Cu=3.596, Rh=3.794, Pd=3.876, Ag=4.063).items()},
    **{el: _cubic(st.bcc, (el,), a, METAL) for el, a in dict(Na=4.209, K=5.208, Ba=5.003, V=3.023).items()},
    "Fe": _cubic(st.bcc, ("Fe",), 2.858, METAL, {"Fe": 3.0}),
    "Ni": _cubic(st.fcc, ("Ni",), 3.507, METAL, {"Ni": 0.8}),
    "Co": System(lambda a, c: st.hcp("Co", a * A, c * A), dict(a=2.507, c=4.069), (12, 12, 8), {"Co": 1.8}),          # measured, room temperature
    **{el: _cubic(st.diamond, (el,), a, INSULATOR) for el, a in dict(C=3.553, Si=5.421, Ge=5.646).items()},
    **{"".join(e): _cubic(st.zincblende, e, a, INSULATOR) for e, a in {("Si", "C"): 4.347, ("Ga", "As"): 5.635}.items()},
    **{"".join(e): _cubic(st.rocksalt, e, a, INSULATOR)
       for e, a in {("Li", "F"): 3.973, ("Li", "Cl"): 5.072, ("Na", "F"): 4.582, ("Na", "Cl"): 5.572, ("Mg", "O"): 4.189}.items()},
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

    @property
    def structure(self) -> st.Structure:
        return SYSTEMS[self.system].build(**self.geometry)

    @property
    def name(self) -> str:
        """The name of the record: system, functional, cutoff, and what differs from the defaults."""
        s, d = SYSTEMS[self.system], type(self)
        more = [(f"{g}{x:.6g}", x != s.geometry[g]) for g, x in self.geometry.items()]
        more += [("k" + "x".join(map(str, self.k)), self.k != s.kmesh),
                 ("-".join(["moments"] + [f"{lab}{m:g}" for lab, m in self.moments.items()]) if self.moments else "nospin", self.moments != s.moments),
                 (f"smearing{self.smearing:g}", self.smearing != d.smearing), (self.pseudo, self.pseudo != d.pseudo), (f"tol{self.tol:g}", self.tol != d.tol), (f"maxiter{self.maxiter}", self.maxiter != d.maxiter),
                 (f"ratio{self.ratio:g}", self.ratio != d.ratio),
                 ("" if self.fixed is None else f"fixed{self.fixed:g}", self.fixed is not None)]
        return "_".join([self.system, self.functional, f"{self.ecut:g}"] + [t for t, on in more if on])


def _values(text):
    if ":" in text:
        start, stop, n = text.split(":")
        return [round(float(x), 6) for x in np.linspace(float(start), float(stop), int(n))]
    return [float(x) for x in text.split(",")]


READ = dict(k=lambda t: tuple(int(n) for n in t.split("x")), smearing=float, pseudo=str, tol=float, maxiter=int, fixed=float, ratio=float,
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
