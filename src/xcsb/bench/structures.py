"""Crystal cells. Lattice rows in bohr, fractional positions, one species label per atom.

Species labels are distinct names for the same element when sites must carry different starting magnetizations
(antiferromagnets: e.g. "Ni1", "Ni2"); every label maps to its element (and so to its pseudopotential).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BOHR_PER_ANGSTROM = 1.0 / 0.529177210903


@dataclass(frozen=True)
class Structure:
    name: str
    lattice: np.ndarray            # (3, 3) rows a_i, bohr
    labels: tuple                  # per atom: species label
    frac: np.ndarray               # (nat, 3) fractional coordinates
    elements: dict                 # label -> element symbol

    @property
    def nat(self):
        return len(self.labels)

    @property
    def species(self):
        """Distinct labels in first-appearance order."""
        out = []
        for lab in self.labels:
            if lab not in out:
                out.append(lab)
        return out

    @property
    def volume(self):
        return abs(float(np.linalg.det(self.lattice)))

    def cartesian(self):
        return self.frac @ self.lattice


def _s(name, lattice, labels, frac, elements=None):
    labels = tuple(labels)
    elements = elements or {lab: lab for lab in labels}
    return Structure(name, np.asarray(lattice, dtype=float), labels, np.asarray(frac, dtype=float), dict(elements))


def bcc(el, a):
    return _s(f"bcc-{el}", 0.5 * a * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]), [el], [[0, 0, 0]])


def fcc(el, a):
    return _s(f"fcc-{el}", 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), [el], [[0, 0, 0]])


def diamond(el, a):
    return _s(f"diamond-{el}", 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), [el, el], [[0, 0, 0], [0.25] * 3])


def zincblende(a_el, b_el, a):
    return _s(f"zb-{a_el}{b_el}", 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), [a_el, b_el],
              [[0, 0, 0], [0.25] * 3])


def rocksalt(a_el, b_el, a):
    return _s(f"rs-{a_el}{b_el}", 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), [a_el, b_el],
              [[0, 0, 0], [0.5] * 3])


def cesium_chloride(a_el, b_el, a):
    return _s(f"cscl-{a_el}{b_el}", a * np.eye(3), [a_el, b_el], [[0, 0, 0], [0.5] * 3])


def hcp(el, a, c):
    lat = np.array([[a, 0, 0], [-0.5 * a, 0.5 * np.sqrt(3) * a, 0], [0, 0, c]])
    return _s(f"hcp-{el}", lat, [el, el], [[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]])


def rocksalt_afm2(tm, o, a):
    """Rocksalt TM-O with AFM-II order: ferromagnetic (111) planes stacked antiferromagnetically along [111].
    Rhombohedral cell a1 = a(1, 1/2, 1/2), a2 = a(1/2, 1, 1/2), a3 = a(1/2, 1/2, 1) (volume a^3/2, two formula units);
    TM1 at 0, TM2 at (a1+a2+a3)/2, O at (a1+a2+a3)/4 and 3(a1+a2+a3)/4. Labels tm+'1', tm+'2' (opposite moments)."""
    lat = a * np.array([[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]])
    labels = [tm + "1", tm + "2", o, o]
    frac = [[0, 0, 0], [0.5] * 3, [0.25] * 3, [0.75] * 3]
    return _s(f"afm2-{tm}{o}", lat, labels, frac, {tm + "1": tm, tm + "2": tm, o: o})


def tenorite(a, b, c, beta, y):
    """CuO (C2/c; beta in radians; O at (0, y, 1/4)) with the collinear order of the propagation vector (1/2, 0, -1/2): antiparallel along [1 0 -1], parallel along [1 0 1] and b. Cell
    a + c, b, c - a, eight formula units; labels Cu1, Cu2 of opposite moments. The sign between the two sublattices that the C centering connects is free: the two choices are mirror images."""
    lat = np.array([[a, 0, 0], [0, b, 0], [c * np.cos(beta), 0, c * np.sin(beta)]])
    cu = [[0.25, 0.25, 0], [0.75, 0.25, 0.5], [0.75, 0.75, 0], [0.25, 0.75, 0.5]]
    s = supercell(_s("CuO", lat, ["Cu"] * 4 + ["O"] * 4, cu + [[0, y, 0.25], [0, -y, 0.75], [0.5, 0.5 + y, 0.25], [0.5, 0.5 - y, 0.75]]), [[1, 0, 1], [0, 1, 0], [-1, 0, 1]], "CuO-AF1")
    x = s.cartesian() @ np.linalg.inv(lat)
    up = np.cos(np.pi * (x[:, 0] - x[:, 2])) > 0
    labels = [("Cu1" if u else "Cu2") if e == "Cu" else e for e, u in zip(s.labels, up)]
    return _s(s.name, s.lattice, labels, s.frac, dict(Cu1="Cu", Cu2="Cu", O="O"))


def fcc111_slab(el, a, layers, vacuum, root3=False):
    """fcc (111) slab at bulk positions, centred at z = 0 (inversion centre for odd `layers`); vacuum (bohr) is the distance between the outermost atomic
    planes of neighbouring images. Cell (1 x 1), one atom per layer, or with root3 (sqrt3 x sqrt3)R30, three atoms per layer."""
    d, p = a / np.sqrt(3.0), a / np.sqrt(2.0)
    c = (layers - 1) * d + vacuum
    lat = np.array([[p, 0, 0], [-0.5 * p, 0.5 * np.sqrt(3) * p, 0], [0, 0, c]])
    mid = (layers - 1) // 2
    frac = np.array([[((i - mid) % 3) / 3.0, (2 * (i - mid) % 3) / 3.0, (i - 0.5 * (layers - 1)) * d / c] for i in range(layers)])
    s = _s(f"fcc111-{el}{layers}", lat, [el] * layers, frac)
    return supercell(s, [[2, 1, 0], [-1, 1, 0], [0, 0, 1]], f"fcc111r3-{el}{layers}") if root3 else s


def supercell(s: Structure, M, name) -> Structure:
    """The cell with lattice rows M A (M integer, det M > 0)."""
    M = np.asarray(M)
    n, inv = int(round(np.linalg.det(M))), np.linalg.inv(M)
    r = np.arange(-np.abs(M).sum(), np.abs(M).sum() + 1)
    shifts = np.stack(np.meshgrid(*[r if M[i, i] != 1 or np.abs(M[i]).sum() > 1 or np.abs(M[:, i]).sum() > 1 else [0] for i in range(3)], indexing="ij")).reshape(3, -1).T
    y = shifts @ inv                                                       # the lattice points of A inside the new cell
    inside = np.unique(np.round((y - np.floor(y + 1e-9))[np.all((y > -1e-9) & (y < 1 - 1e-9), axis=1)], 9), axis=0)
    if len(inside) != n:
        raise ValueError(f"supercell: {len(inside)} lattice points, expected {n}")
    frac = [x @ inv + t for x in s.frac for t in inside]
    return _s(name, M @ s.lattice, [lab for lab in s.labels for _ in range(n)], frac, s.elements)


def on_both_faces(slab: Structure, atoms, name) -> Structure:
    """A slab with inversion centre at 0 and adsorbed atoms on both faces, so that the cell has no dipole moment: atoms = [(element, layer, height)],
    above the first atom of `layer` (0: the outermost one, 1: the next, ...), height (bohr) above the outermost plane."""
    z = np.round(slab.cartesian()[:, 2], 6)
    planes, c = np.unique(z)[::-1], slab.lattice[2, 2]
    if not np.allclose(planes, -planes[::-1]):
        raise ValueError("on_both_faces needs a slab centred at 0")
    top = [np.append(slab.frac[np.flatnonzero(z == planes[layer])[0]][:2], (planes[0] + h) / c) for _, layer, h in atoms]
    if any(2 * t[2] > 1 for t in top):
        raise ValueError(f"{name}: the adsorbed atoms of neighbouring images overlap; more vacuum is needed")
    el = [e for e, _, _ in atoms]
    return _s(name, slab.lattice, list(slab.labels) + el + el, np.concatenate([slab.frac, top, [-t for t in top]]), slab.elements | {e: e for e in el})


def honeycomb(el, p, c):
    """A flat honeycomb layer at z = 0, inversion centre at 0; p: lattice constant, c: cell height (bohr)."""
    lat = np.array([[p, 0, 0], [-0.5 * p, 0.5 * np.sqrt(3) * p, 0], [0, 0, c]])
    return _s(f"honeycomb-{el}", lat, [el, el], [[1 / 3, 2 / 3, 0], [2 / 3, 1 / 3, 0]])


def box(name, labels, positions, side):
    """An isolated atom or molecule in a cubic box (positions in bohr)."""
    return _s(name, side * np.eye(3), labels, np.asarray(positions, dtype=float) / side)


def atom(el, sides):
    """A free atom in an orthorhombic cell (bohr)."""
    return _s(f"atom-{el}", np.diag(sides), [el], [[0, 0, 0]])


def hydroxyl_in_water(side):
    """OH with its four nearest water molecules (O-O 2.8 A, tetrahedral; not relaxed) in a cubic box: 39 valence electrons, one of them unpaired. For timings."""
    A, c, t = BOHR_PER_ANGSTROM, np.cos(np.radians(104.5)), np.sin(np.radians(104.5))
    d = np.array([[0, 0, 1], [8 ** 0.5, 0, -1], [-2 ** 0.5, 6 ** 0.5, -1], [-2 ** 0.5, -6 ** 0.5, -1]]) / np.array([[1], [3], [3], [3]])
    labels, x = ["O1", "H"], [[0, 0, 0], 0.97 * d[0]]
    for k, v in enumerate(d):
        n = np.cross(v, [0.3, 1.0, 0.2])
        n /= np.linalg.norm(n)
        o, half = 2.8 * v, np.radians(52.25)
        h = [0.96 * (np.cos(half) * v + e * np.sin(half) * n) for e in (1, -1)] if k == 0 else [-0.96 * v, -0.96 * (c * v + t * n)]
        labels += ["O", "H", "H"]
        x += [o, o + h[0], o + h[1]]
    return _s("OH-4H2O", side * np.eye(3), labels, (np.array(x) * A + side / 2) / side, {"O1": "O", "O": "O", "H": "H"})


def neighbours(s: Structure, i: int, rmax: float):
    """(distance, label) of every atom within rmax of atom i (periodic images), sorted by distance."""
    cart = s.cartesian()
    out = []
    rng = range(-3, 4)
    for n1 in rng:
        for n2 in rng:
            for n3 in rng:
                shift = n1 * s.lattice[0] + n2 * s.lattice[1] + n3 * s.lattice[2]
                for j in range(s.nat):
                    d = float(np.linalg.norm(cart[j] + shift - cart[i]))
                    if 1e-8 < d <= rmax:
                        out.append((d, s.labels[j]))
    return sorted(out)
