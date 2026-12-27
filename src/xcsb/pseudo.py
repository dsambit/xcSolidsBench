"""The sets of pseudopotentials and the checks of their files: norm-conserving, sha256 = manifest."""
from __future__ import annotations

import hashlib
import json
import os
import re

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "pseudo")


STANDARD = "r2SCAN-reg_sr"           # our own set: made with r2SCAN-reg, with a model core for the density and tau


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


def check_element(element: str, family: str = STANDARD, root: str | None = None) -> dict:
    """The manifest entry of `element` in a set of pseudopotentials after checking its file (sha256, norm-conserving). Raises PseudoError. The files of a set
    lie in the folder of its name under root, by default $XCSB_PSEUDO_DIR or pseudo/ of the repository. An element is found by its symbol, or by the only
    name that begins with it (Fe-sp)."""
    pseudo_dir, man = os.path.join(root or os.environ.get("XCSB_PSEUDO_DIR") or FOLDER, family), manifest(family)
    names = [n for n in man["files"] if n == element] or [n for n in man["files"] if n.split("-")[0] == element]
    if len(names) != 1:
        raise PseudoError(f"{element}: {len(names)} pseudopotentials in the set {family} ({', '.join(names)})")
    entry = man["files"][names[0]]
    path = os.path.join(pseudo_dir, entry["file"])
    if not os.path.exists(path):
        raise PseudoError(f"{path}: missing (fetch with scripts/fetch_pseudos.py)")
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if digest != entry["sha256"]:
        raise PseudoError(f"{path}: sha256 {digest} != manifest {entry['sha256']}")
    h = upf_header(path)
    if h["pseudo_type"] != "NC":
        raise PseudoError(f"{path}: pseudo_type {h['pseudo_type']}: only norm-conserving pseudopotentials are supported")
    return dict(entry, path=path, header=h)
