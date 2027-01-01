"""The sets of pseudopotentials and the checks of their files: norm-conserving, sha256 = manifest."""
from __future__ import annotations

import hashlib
import json
import os
import re

from .data import read

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "pseudo")


STANDARD = "r2SCAN-reg_sr"           # our own set: made with r2SCAN-reg, with a model core for the density and tau
SETS = (STANDARD, f"{STANDARD}_stringent", f"{STANDARD}_ultra_stringent")              # with more and more core states in the valence; the later ones take the rest of the elements from STANDARD
LADDER = "ladder"                    # for every element the set of data/atoms.csv, STANDARD for an element that is not there


class PseudoError(RuntimeError):
    pass


def manifest(family: str) -> dict:
    path = os.path.join(FOLDER, "MANIFEST.json" if family == "sg15-1.2" else f"MANIFEST-{family}.json")
    if not os.path.exists(path):
        raise PseudoError(f"no set of pseudopotentials {family!r} ({path})")
    return json.load(open(path))


def upf_header(path: str) -> dict:
    txt = open(path, errors="replace").read(200000)
    def attr(name):
        m = re.search(name + r'\s*=\s*"\s*([^"]*?)\s*"', txt)
        return m.group(1) if m else None
    return {"pseudo_type": attr("pseudo_type"), "core_correction": attr("core_correction"),
            "z_valence": float(attr("z_valence")), "functional": attr("functional"), "relativistic": attr("relativistic")}


def choice(element: str) -> str:
    """The set of an element in LADDER."""
    return read("atoms").get(element, {}).get("pseudo", STANDARD)


def _find(element, family):
    """(the set that holds the file, its entry in the manifest). An element is found by its symbol, or by the only name that begins with it (Fe-sp)."""
    if family == LADDER:
        return _find(element, choice(element))
    man = manifest(family)
    names = [n for n in man["files"] if n == element] or [n for n in man["files"] if n.split("-")[0] == element]
    if not names and "rest" in man:
        return _find(element, man["rest"]["set"])
    if len(names) != 1:
        raise PseudoError(f"{element}: {len(names)} pseudopotentials in the set {family} ({', '.join(names)})")
    return family, man["files"][names[0]]


def entry(element: str, family: str = STANDARD) -> dict:
    """The manifest entry of an element in a set, without a look at its file."""
    return _find(element, family)[1]


def check_element(element: str, family: str = STANDARD, root: str | None = None) -> dict:
    """The manifest entry of `element` in a set of pseudopotentials after checking its file (sha256, norm-conserving). Raises PseudoError. The files of a set
    lie in the folder of its name under root, by default $XCSB_PSEUDO_DIR or pseudo/ of the repository; an element that the set takes from another one (rest) in that one's."""
    home, entry = _find(element, family)
    path = os.path.join(root or os.environ.get("XCSB_PSEUDO_DIR") or FOLDER, home, entry["file"])
    if not os.path.exists(path):
        raise PseudoError(f"{path}: missing (fetch with scripts/fetch_pseudos.py)")
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if digest != entry["sha256"]:
        raise PseudoError(f"{path}: sha256 {digest} != manifest {entry['sha256']}")
    h = upf_header(path)
    if h["pseudo_type"] != "NC":
        raise PseudoError(f"{path}: pseudo_type {h['pseudo_type']}: only norm-conserving pseudopotentials are supported")
    return dict(entry, path=path, header=h)
