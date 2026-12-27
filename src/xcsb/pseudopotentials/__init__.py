"""PBE pseudopotentials with core corrections for the density and the kinetic-energy density, from pseudo core orbitals.

core.py      the model core
generate.py  oncvpsp (our fork) and the PseudoDojo inputs: build, runs, files
upf.py       the sections of the UPF file
validate.py  tests of the generated pseudopotentials against the all-electron atom

    python -m xcsb.pseudopotentials Al Fe-sp ...        files in pseudo/pbe-core, records in pseudo/MANIFEST-pbe-core.json"""
