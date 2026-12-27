"""One calculation is one line of text, on the command line and in list files:

    SYSTEM FUNCTIONAL ECUT [a=4.05] [k=10x10x10] [smearing=0.01] [tol=1e-6] [maxiter=60]

SYSTEM: a name of SYSTEMS; FUNCTIONAL: a name known to xcsb.planewave.functionals; ECUT: cutoff of the orbitals in Ry; a: lattice constant in Angstrom
and k: Gamma-centred mesh, both by default those of the system; smearing: Gaussian width in Ry; tol: residual of the potential in Ha."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import structures as st

A = st.BOHR_PER_ANGSTROM


@dataclass(frozen=True)
class System:
    build: Callable            # lattice constant (Angstrom) -> Structure
    a: float                   # the default lattice constant (Angstrom)
    kmesh: tuple


SYSTEMS = {"Al": System(lambda a: st.fcc("Al", a * A), 4.05, (10, 10, 10)),
           "Li": System(lambda a: st.bcc("Li", a * A), 3.45, (10, 10, 10)),
           "Pt": System(lambda a: st.fcc("Pt", a * A), 3.92, (10, 10, 10)),
           "Al111x5": System(lambda a: st.fcc111_slab("Al", a * A, 5, 12 * A), 4.05, (10, 10, 1)),        # five layers, 12 Angstrom of vacuum
           "Pt111x5": System(lambda a: st.fcc111_slab("Pt", a * A, 5, 12 * A), 3.92, (10, 10, 1))}


@dataclass(frozen=True)
class Case:
    system: str
    functional: str
    ecut: float                # Ry
    a: float | None = None     # Angstrom
    k: tuple | None = None
    smearing: float = 0.01     # Ry
    tol: float = 1e-6          # Ha
    maxiter: int = 60

    def __post_init__(self):
        if self.system not in SYSTEMS:
            raise KeyError(f"no system {self.system!r}; known: {', '.join(SYSTEMS)}")
        s = SYSTEMS[self.system]
        object.__setattr__(self, "a", self.a or s.a)
        object.__setattr__(self, "k", tuple(self.k or s.kmesh))

    @property
    def structure(self) -> st.Structure:
        return SYSTEMS[self.system].build(self.a)

    @property
    def name(self) -> str:
        """The name of the record: system, functional, cutoff, and what differs from the defaults."""
        s, d = SYSTEMS[self.system], type(self)
        more = [(f"a{self.a:g}", self.a != s.a), ("k" + "x".join(map(str, self.k)), self.k != s.kmesh), (f"smearing{self.smearing:g}", self.smearing != d.smearing),
                (f"tol{self.tol:g}", self.tol != d.tol), (f"maxiter{self.maxiter}", self.maxiter != d.maxiter)]
        return "_".join([self.system, self.functional, f"{self.ecut:g}"] + [t for t, on in more if on])


READ = dict(a=float, k=lambda t: tuple(int(n) for n in t.split("x")), smearing=float, tol=float, maxiter=int)


def parse(line: str) -> Case:
    try:
        system, functional, ecut, *options = line.split()
        pairs = [o.split("=") for o in options]
        case = Case(system, functional, float(ecut), **{key: READ[key](value) for key, value in pairs})
        if len(case.k) != 3:
            raise ValueError("k needs three numbers")
        return case
    except (ValueError, KeyError) as e:
        raise ValueError(f"case {line!r}: {e}") from None


def read_list(path) -> list[Case]:
    """The cases of a file: one per line; empty lines and what follows a # are left out."""
    lines = [line.split("#")[0].strip() for line in open(path)]
    return [parse(line) for line in lines if line]
