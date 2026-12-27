# xcSolidsBench

Tests of exchange-correlation functionals in solids with our own plane-wave solver, `xcsb.planewave`: self-consistent generalized Kohn-Sham calculations with
norm-conserving pseudopotentials, k-points, space-group symmetry and smearing, on the CPU (numpy) or a GPU (cupy). It runs libxc functionals (PBE, r2SCAN, TPSS), the SCH-SI hole model of
xcHoleModelMeta, whose smeared orbital gradients no standard code offers, and any of them with the metaVV10 dispersion term.

Design, formulas and what comes next: [DESIGN.md](DESIGN.md).

## Use

    python -m xcsb run "Al SCH-SI 100" --out DIR --gpu                                   # one case: SYSTEM FUNCTIONAL ECUT(Ry) [options]
    python -m xcsb run "Al r2SCAN 100" "Al111x5 r2SCAN 100 k=12x12x1" --out DIR --gpu    # several
    python -m xcsb run --list FILE --out DIR --gpu                                       # one case per line of FILE
    python -m xcsb run "Al SCH-SI 100 a=3.9:4.2:7" --out DIR --gpu                       # a curve: lattice constant and bulk modulus
    python -m xcsb run "Xe-Cu111 PBE 80 h=3.2,3.6,4,5,8" --out DIR --gpu                 # adsorption energy over the height
    python -m xcsb table DIR                                                             # the records, and the properties made of them

`python -m xcsb run --help` lists the systems and the options of a case. Each case leaves one self-describing JSON record; a case that has a record is not repeated.

Requirements: numpy, scipy, jax, pyscf (libxc) and the package `xchole` of xcHoleModelMeta on the Python path; cupy for `--gpu`. Pseudopotentials (SG15):
`python scripts/fetch_pseudos.py pseudo/sg15-1.2 pseudo/MANIFEST.json`; another folder is given by `XCSB_PSEUDO_DIR`.

On Perlmutter, a list of cases on one or four GPUs in one self-terminating allocation: `scripts/perlmutter/launch_planewave.sh` (arguments in its header).

A new functional is one object with a small contract; the solver, its device kernels and the mixing stay as they are (DESIGN.md, Sec. 4b).

## Layout
- `src/xcsb/planewave/`: the solver
- `src/xcsb/bench/`: cells, cases, runs and records, properties from records, tables
- `src/xcsb/functional/`: libxc and the contract of a functional at one point
- `src/xcsb/pseudopotentials/`: generation and tests of PBE pseudopotentials with a model core (density and kinetic energy density)
- `reports/`: finished notes; `explore/`: explorations; `results/`: tables of runs in 2026-11 with retired model versions
- `tests/`: `pytest`, under a minute on a laptop
- `qe/`: an optional, unused interface to Quantum ESPRESSO for GPUs

The earlier Quantum ESPRESSO route (QEpy) and its studies are in the git history up to commit 2ee535e.
