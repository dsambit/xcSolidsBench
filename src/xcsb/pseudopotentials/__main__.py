"""Generate pseudopotentials by the names of their PseudoDojo inputs (Al, Al-sp, Fe-sp, H, ...) and record them in the set's manifest."""
import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import generate, table, validate

REPO = Path(__file__).resolve().parents[3]
# folder under pseudo/: (program, PseudoDojo's table, or our own inputs `ultra_stringent`, generate.ULTRA_STRINGENT). The stringent and the
# extra-stringent set hold only what differs from the standard one and refer to that for the rest.
SETS = {"pbe-core": (generate.ONCVPSP, "standard"), "r2SCAN-reg_sr": (generate.METAPSP, "standard"),
        "r2SCAN-reg_sr_stringent": (generate.METAPSP, "stringent"), "r2SCAN-reg_sr_ultra_stringent": (generate.METAPSP, "ultra_stringent")}
REST = {"r2SCAN-reg_sr_stringent": "r2SCAN-reg_sr", "r2SCAN-reg_sr_ultra_stringent": "r2SCAN-reg_sr"}

p = argparse.ArgumentParser(prog="python -m xcsb.pseudopotentials", description=__doc__)
p.add_argument("set", choices=SETS, help="folder of the files under pseudo/")
p.add_argument("names", nargs="*", help="names, or `all` for the set's table")
p.add_argument("--external", type=Path, default=REPO.parent / "external", help="folder with the oncvpsp clone; sources, builds and runs go there")
p.add_argument("--jobs", type=int, default=4, help="elements at a time")
p.add_argument("--validate", action="store_true", help="print the tests of each pseudopotential")
p.add_argument("--store", action="store_true", help="copy the set, its manifest and a README to pseudos/<set> of the oncvpsp clone")
a = p.parse_args()

(program, which), path = SETS[a.set], REPO / f"pseudo/MANIFEST-{a.set}.json"
members, rest = generate.table(a.external, which), []
if a.set in REST:
    standard = generate.table(a.external, "standard")
    here = {n.split("-")[0] for n in members if n not in standard}
    members, rest = [n for n in members if n not in standard], [n for n in standard if n.split("-")[0] not in here]
names = members if a.names == ["all"] else a.names
generate.executable(a.external, program)
manifest = json.loads(path.read_text()) if path.exists() else {"files": {}}
if manifest.get("fork") != program.commit:                                      # one generator for all files of a set
    manifest = {"files": {}}
manifest |= {"family": f"ONCV {program.functional}, scalar-relativistic, with a model core of orbitals", "program": program.name, "table": which,
             "fork": program.commit, "inputs": " ".join(generate.INPUTS)}
if rest:
    manifest["rest"] = {"set": REST[a.set], "names": rest}
with ThreadPoolExecutor(a.jobs) as pool:
    entries = pool.map(lambda n: generate.generate(a.external, n, REPO / "pseudo" / a.set, program), names)
    for name, (e, x) in zip(names, entries):
        meta = validate.META[program.functional]
        e |= {"e_cut_recommended_Ha": table.recommended(e), "atom_tests_meV": validate.atom_tests(x, meta), "core_cut_meV": validate.cut_core(x, meta)}
        manifest["files"][name] = json.loads(json.dumps(e))
        path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
        print(f"{name}: z = {e['z_valence']:g}, E_cut = {e['e_cut_recommended_Ha']:g} Ha, r_m = {e['r_m']}, core {' '.join(e['core_shells']) or 'none'}", flush=True)
if a.validate:
    for name in names:
        print(name)
        validate.report(a.external, name, program)
if a.store:
    to = a.external / "oncvpsp/pseudos" / a.set
    to.mkdir(parents=True, exist_ok=True)
    for e in manifest["files"].values():
        shutil.copy(REPO / "pseudo" / a.set / e["file"], to)
    shutil.copy(path, to / "MANIFEST.json")
    text = table.readme(a.set, program.functional, manifest)
    if rest:
        text += table.compared(json.loads((REPO / f"pseudo/MANIFEST-{REST[a.set]}.json").read_text()), manifest)
    (to / "README.md").write_text(text)
