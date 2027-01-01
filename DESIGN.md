# xcSolidsBench: design

Tests of exchange-correlation functionals in solids, run self-consistently (generalized Kohn-Sham) with our own plane-wave solver, nonlocalXCPW: lattice
constants, bulk moduli, surface energies, magnetic moments, band gaps. The solver is the primary and default code for every plane-wave calculation of the project.
No phonons, response, forces or stresses.

In the git history: the earlier route through Quantum ESPRESSO and QEpy with its studies (up to commit 2ee535e); the Fortran interface to Quantum ESPRESSO for GPUs, the
tables of retired model versions and the explorations behind the notes on the filtered Laplacian (up to commit d851df2).

**Clean room.** The code is derived from the physics and from public sources and documentation. No code from a collaborator's fork of the model repository or from
any "scanfam" repository is read or used.

---

## 1. Layout

| part | content |
|---|---|
| `src/xcsb/bench/` | `structures.py` cells and slabs; `cases.py` named systems, a calculation as a line of text; `run.py` cases → records; `properties.py` lattice constants, surface and adsorption energies from records; `tables.py`; `eos.py` fit of an energy curve |
| `src/xcsb/__main__.py` | the command line, `python -m xcsb` |
| `src/xcsb/pseudopotentials/` | generation of pseudopotentials with a model core of orbitals (density and τ) and their tests: PBE with oncvpsp, r2SCAN-reg with METAPSP, both in our oncvpsp fork at a pinned commit, from PseudoDojo's PBE inputs. The changes to these are in one table (`generate.py`); a ghost below the bound states is an error |
| `src/xcsb/pseudo.py`, `pseudo/` | manifests and checks of the pseudopotential files. A manifest has the sha256 and, for our own sets, the source, the changes, cutoffs (the recommended one covers the valence orbitals and the model core) and errors of every file; the stringent set refers to the standard one for the elements they share. The files are never committed here: ours are in the fork (`pseudos/<set>`), `scripts/fetch_pseudos.py` gets them |
| `scripts/perlmutter/` | `launch_planewave.sh`, `job_planewave.sh`: a list of cases on one to four GPUs |
| `reports/` | finished notes, each with its data and `make.py` |
| `explore/` | explorations; they import the package read-only |

Dependencies point one way: `bench` → the solver `nonlocalxcpw`; `bench` also imports the project's functionals, `xchole.planewave`. The solver, its device kernels and the mixing never name or special-case a functional, and
the solver knows nothing of systems, records or files of cases.

## 2. Milestones

| | content | status |
|---|---|---|
| 1 | bulk and slab ground states, one command, records | done |
| 2 | core corrections: ρ and τ of the core | next |
| 3 | magnetic moments from spin-polarized starts | free moment done; fixed total moment open |
| 4 | lattice constants and bulk moduli: energy curves with one gradient kernel per curve | code done; production runs open |
| 5 | surface energies; physisorption: Xe/Cu(111), graphene/Ni(111) | code done; production runs open |
| 6 | bands along a path, gaps | |
| 7 | several GPUs, over k-points and bands (Sec. 4, Several GPUs) | done on one node; k-point batching open |

**Rules for the numbers.** Magnetic moments, gaps and lattice constants are validation data: never in an objective, never used to choose a parameter. Comparisons with
experiment at a fixed lattice, and of computed lattice constants, use static-lattice values: the measured value minus the zero-point expansion given by the source.
Every functional is computed with the same pseudopotentials, our r2SCAN-reg set (`pseudo.STANDARD`), or another set that the table states; SG15 serves old records and comparisons only.
Magnetism and spin-sensitive energies use the set `r2SCAN-reg_sr_ultra_stringent` (C and N with 1s, Ti to Ni with 2s 2p in the valence; `pseudo=r2SCAN-reg_sr_ultra_stringent`): with the standard files the free atoms' energy of spin polarization is off by up to
1.1 eV (Mn; here 0.13 eV). Its cutoffs are 236 Ry (C) to 662 Ry (Ni); slabs, lattice constants and everything without open 3d shells stay with the standard set. Cutoff and k mesh are converged per property, and a set of energies that is
compared (a curve, a slab and its bulk) uses one cutoff.

**Planned sets.** LC20 (20 cubic solids; definition of Sun et al., Phys. Rev. B 84, 035117 (2011), to be fetched and read); the 64 cubic solids of Zhang, Reilly, Tkatchenko and
Scheffler, New J. Phys. 20, 063020 (2018) (main text and supplement read; its lattice constants are the defaults of `bench/cases.py`); moments of Fe, Co, Ni and the absence of a moment in V and Pd; the
antiferromagnetic monoxides. Reference values go to the archive before use, from papers that have been read.

## 3. Runs and records

    python -m xcsb run "Al SCH-SI 100" "Al111x5 r2SCAN 100 k=12x12x1" --out DIR --gpu
    python -m xcsb run --list FILE --out DIR --gpu
    srun -n 4 ... python -m xcsb run --list FILE --out DIR --gpu --mpi [--grid 2x2]
    python -m xcsb table DIR

With `--mpi` all processes work on one case at a time, one GPU each; `--grid GROUPSxRANKS` replaces the automatic process grid. `scripts/perlmutter/job_planewave.sh` has the full command.

A case is one line, `SYSTEM FUNCTIONAL ECUT [a=] [vacuum=] [h=] [k=] [moments=] [fixed=] [smearing=] [tol=] [maxiter=]` (`bench/cases.py`); what is left out takes the system's or the global default. A record
`DIR/<case>.json` holds the case, the cell, the pseudopotential files with sha256, commits (a "+" marks local changes) and library versions, every iteration, the
energies, the ranges of the inputs and of the potential, the residual by shells of |q| and planar averages; no grid data. A calculation that does not converge
has a record that says so. One that stops with an error leaves a record with the error, the list goes on, and the command returns 1. A case that has a record is
not repeated; to repeat it, move the record away. Several processes can share a list: each line is locked by the process that runs it.

**Curves.** One number of the geometry can be a list or a range, `a=3.9:4.2:7`. The points of such a line run one after the other in one process, all with the filtered-gradient
kernel fitted in the first one (`kernel_from` in the record), so that the kernel's error, however small, does not vary along the curve.

**Moments.** The free moment comes out of an ordinary spin-polarized case. `fixed=M` holds the moment of the cell; the record then has the slope dE/dM = (μ↑ − μ↓)/2, and `table` gives the moment of
zero slope. PBE's slope at the all-electron PBE moment is the spin bias of a pseudopotential; for Fe it is the target of the training term (archive `magnetic_moments/`), so a new Fe file needs these cases again:
`Fe PBE 100 k=16x16x16 smearing=0.01 fixed=2.12` (and 2.22, 2.32).

**Properties** (`bench/properties.py`; printed by `table` wherever the folders hold the records). Only converged records with the same functional, cutoff and smearing are combined.
- a curve over a, five points or more: third-order Birch-Murnaghan fit, a0, B0, B0'. The table marks a minimum near the end of the curve and a bad fit: at a low cutoff the
  number of plane waves jumps along the curve, and the scatter shows in the rms.
- surface energy: γ = (E_slab − N E_bulk) / 2A with the bulk record at the same a, whose k mesh is printed; and, from three thicknesses on, the line E(N) = N E_bulk + 2Aγ, which needs
  no bulk calculation.
- adsorption: per adsorbed unit (one Xe; one C atom of graphene), against the clean slab and the free atom or layer, or, without their records, against the largest
  height of the curve, which must then be large enough; minimum from a cubic spline. The atoms sit on both faces, so the cell has inversion symmetry and no dipole.

**Moments.** `moments=Ni:0.8` gives each atom of a label its starting moment; magnetic systems have one by default, `moments=none` computes without spin. The atomic density n of an atom
with z valence electrons starts as n (1 ± m/z)/2 in the two spins, and the local exchange potential of each spin starts the cycle. The space group keeps atoms of different labels
apart. Records hold the total moment ∫(ρ↑ − ρ↓) and the absolute one ∫|ρ↑ − ρ↓|. Check: bcc Fe, PBE, a = 2.858 Å, 80 Ry, 8×8×8, Gaussian 0.02 Ry: energy within 4 µRy of Quantum
ESPRESSO, moment 2.359 in both.

## 4. The solver

The package `nonlocalxcpw`, repository nonlocalXCPW (design, equations, numerical parameters: its DESIGN.md). Until 7ea9b5a it was `xcsb.planewave` in this repository. `bench/run.py` is the only
module that uses it, besides the libxc wrapper in `pseudopotentials/validate.py`, which takes r2SCAN-reg from `xchole.benchmarks`. The hole model and metaVV10 are registered with it by `xchole.planewave` of xcHoleModelMeta.

## 5. Tests

`pytest` (laptop, under a minute; tests that need a pseudopotential file are skipped without it): cases as text, energy curves and properties from records, the pseudopotential module, runs of a list from the
command line to the table, an error on one of several processes. The solver and the project's functionals are tested in their own repositories.

## 6. Open questions

- Reference data: an `archive` branch in this repository (worktree `refdata/`), or the archive of xcHoleModelMeta?
- The set of 64 solids: all of them, or a subset?
- Energy curves: ±12 % in volume (closer to the minimum) or ±20 % as in Zhang et al.?
