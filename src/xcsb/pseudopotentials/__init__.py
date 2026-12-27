"""Pseudopotentials with core corrections for the density and the kinetic-energy density, from pseudo core orbitals: PBE, and r2SCAN-reg.

core.py      the model core
generate.py  the programs (oncvpsp and METAPSP, both in our fork) and the PseudoDojo inputs: build, runs, files
output.py    what the programs print: ghosts, scattering, errors of the states
upf.py       the sections of the UPF file
validate.py  tests of the generated pseudopotentials against the all-electron atom
table.py     the README of a set, from its manifest

    python -m xcsb.pseudopotentials r2SCAN-reg_sr all              PseudoDojo's standard table: files in pseudo/r2SCAN-reg_sr, record in
                                                                   pseudo/MANIFEST-r2SCAN-reg_sr.json; --store copies the set to the fork
    python -m xcsb.pseudopotentials pbe-core Al Fe-sp --validate   some elements, with all their tests"""
