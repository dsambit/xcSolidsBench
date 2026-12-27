"""Generate pseudopotentials by the names of their PseudoDojo inputs (Al, Al-sp, Fe-sp, H, ...) and record them in the manifest."""
import argparse
import json
from pathlib import Path

from . import generate, validate

REPO = Path(__file__).resolve().parents[3]

p = argparse.ArgumentParser(prog="python -m xcsb.pseudopotentials", description=__doc__)
p.add_argument("names", nargs="+")
p.add_argument("--external", type=Path, default=REPO.parent / "external", help="folder with the oncvpsp clone; sources, builds and runs go there")
p.add_argument("--validate", action="store_true", help="print the tests of each pseudopotential")
a = p.parse_args()

path = REPO / "pseudo/MANIFEST-pbe-core.json"
manifest = json.loads(path.read_text()) if path.exists() else {"files": {}}
for name in a.names:
    entry = generate.generate(a.external, name, REPO / "pseudo/pbe-core")
    manifest = {"family": "ONCV PBE with a model core of orbitals", "oncvpsp": generate.FORK, "inputs": " ".join(generate.INPUTS),
                "files": manifest["files"] | {name: entry}}
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"{name}: z = {entry['z_valence']:g}, E_cut = {entry['e_cut_Ha']:g} Ha, r_m = {entry['r_m']}, core {' '.join(entry['core_shells']) or 'none'}")
    if a.validate:
        validate.report(a.external, name)
