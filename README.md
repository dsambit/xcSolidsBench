# xcSolidsBench

Tests of exchange-correlation functionals in solids with our own plane-wave solver, nonlocalXCPW (package `nonlocalxcpw`): self-consistent generalized Kohn-Sham calculations with
norm-conserving pseudopotentials, k-points, space-group symmetry and smearing, on the CPU (numpy) or a GPU (cupy). It runs libxc functionals (PBE, r2SCAN, TPSS), the SCH-SI hole model of
xcHoleModelMeta, whose filtered orbital gradients no standard code offers, and any of them with the metaVV10 dispersion term.

Design, formulas and what comes next: [DESIGN.md](DESIGN.md).

## Use

    python -m xcsb run "Al SCH-SI 100" --out DIR --gpu                                   # one case: SYSTEM FUNCTIONAL ECUT(Ry) [options]
    python -m xcsb run "Al r2SCAN 100" "Al111x5 r2SCAN 100 k=12x12x1" --out DIR --gpu    # several
    python -m xcsb run --list FILE --out DIR --gpu                                       # one case per line of FILE
    python -m xcsb run "Al SCH-SI 100 a=3.9:4.2:7" --out DIR --gpu                       # a curve: lattice constant and bulk modulus
    python -m xcsb run "Xe-Cu111 PBE 80 h=3.2,3.6,4,5,8" --out DIR --gpu                 # adsorption energy over the height
    python -m xcsb table DIR                                                             # the records, and the properties made of them
    python -m xcsb set LC20 --functional PBE --out DIR --gpu                             # a whole set: LC20, Sol62, Sol62-cohesive, SCBG15, magnetic
    python -m xcsb set LC20 --table DIR                                                  # every solid against its reference, and the mean errors

`python -m xcsb run --help` lists the systems and the options of a case. Each case leaves one self-describing JSON record; a case that has a record is not repeated.

Requirements: numpy, scipy, jax, pyscf (libxc) and the packages `nonlocalxcpw` of nonlocalXCPW and `xchole` of xcHoleModelMeta on the Python path; cupy for `--gpu`. The standard pseudopotentials
are our own set `r2SCAN-reg_sr` (72 elements, made with r2SCAN-reg, model cores for the density and tau); `r2SCAN-reg_sr_stringent` has harder files for 30 of them. They are stored in our
private oncvpsp fork (branch xcsb, folder `pseudos/`, with a README of recommended cutoffs and errors; `e_cut_recommended_Ha` in the manifests):
`python scripts/fetch_pseudos.py pseudo/r2SCAN-reg_sr pseudo/MANIFEST-r2SCAN-reg_sr.json <clone of the fork>`; `XCSB_PSEUDO_DIR` names another folder of sets. SG15
(`pseudo=sg15-1.2`) serves comparisons only: `python scripts/fetch_pseudos.py pseudo/sg15-1.2 pseudo/MANIFEST.json`. Making them needs gfortran, cmake and that clone
in `../external/oncvpsp`: `python -m xcsb.pseudopotentials r2SCAN-reg_sr all`.

On Perlmutter, a list of cases on one or four GPUs in one self-terminating allocation: `scripts/perlmutter/launch_planewave.sh` (arguments in its header).

A new functional is one object with a small contract; the solver, its device kernels and the mixing stay as they are (DESIGN.md of nonlocalXCPW).

## Layout
- `src/xcsb/bench/`: cells, cases, runs and records, properties from records, tables, the sets
- `src/xcsb/data/`: crystals, atoms and reference values of the sets, with their sources
- `src/xcsb/pseudopotentials/`: generation and tests of PBE and r2SCAN-reg pseudopotentials with a model core (density and kinetic energy density)
- `reports/`: finished notes; `explore/`: explorations
- `tests/`: `pytest`, under a minute on a laptop

Earlier Quantum ESPRESSO routes and studies are in the git history (DESIGN.md, first section).
