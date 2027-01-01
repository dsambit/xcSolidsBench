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
| `src/xcsb/bench/` | `structures.py` cells and slabs; `cases.py` named systems, a calculation as a line of text; `run.py` cases → records; `properties.py` lattice constants, surface and adsorption energies from records; `tables.py`; `eos.py` fit of an energy curve; `sets.py` the sets with reference values (Sec. 3, Sets) |
| `src/xcsb/data/` | the crystals and free atoms of the sets and the reference values, one small table per file, with the source of every column at its top |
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
| 4 | lattice constants and cohesive energies: LC20, Sol62 | code done; production runs open |
| 5 | surface energies; physisorption: Xe/Cu(111), graphene/Ni(111) | code done; production runs open |
| 6 | bands along a path, gaps: SCBG15 | code done (needs nonlocalXCPW 1.2); production runs open |
| 7 | several GPUs, over k-points and bands (Sec. 4, Several GPUs) | done on one node; k-point batching open |

**Rules for the numbers.** Magnetic moments, gaps and lattice constants are validation data: never in an objective, never used to choose a parameter. Comparisons with
experiment at a fixed lattice, and of computed lattice constants, use static-lattice values: the measured value minus the zero-point expansion given by the source.
Every functional is computed with the same pseudopotentials, our r2SCAN-reg set (`pseudo.STANDARD`), or another set that the table states; SG15 serves old records and comparisons only.
Magnetism and spin-sensitive energies use the set `r2SCAN-reg_sr_ultra_stringent` (C and N with 1s, Ti to Ni with 2s 2p in the valence; `pseudo=r2SCAN-reg_sr_ultra_stringent`): with the standard files the free atoms' energy of spin polarization is off by up to
1.1 eV (Mn; here 0.13 eV). Its cutoffs are 236 Ry (C) to 662 Ry (Ni); slabs, lattice constants and everything without open 3d shells stay with the standard set. Cutoff and k mesh are converged per property, and a set of energies that is
compared (a curve, a slab and its bulk) uses one cutoff.

**Reference values** go to `src/xcsb/data/` before use, from papers that have been read.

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
- a curve over a, five points or more: third-order Birch-Murnaghan fit to the energies at zero width of the smearing (`properties.static`), a0, B0, B0'. The table marks a minimum near the end of the curve and a bad fit: at a low cutoff the
  number of plane waves jumps along the curve, and the scatter shows in the rms.
- surface energy: γ = (E_slab − N E_bulk) / 2A with the bulk record at the same a, whose k mesh is printed; and, from three thicknesses on, the line E(N) = N E_bulk + 2Aγ, which needs
  no bulk calculation.
- adsorption: per adsorbed unit (one Xe; one C atom of graphene), against the clean slab and the free atom or layer, or, without their records, against the largest
  height of the curve, which must then be large enough; minimum from a cubic spline. The atoms sit on both faces, so the cell has inversion symmetry and no dipole.

**Sets.** One command runs all cases of a set that have no record yet, another one prints every solid against its reference and the mean errors:

    python -m xcsb set LC20 --functional PBE --out DIR --gpu
    python -m xcsb set LC20 --table DIR

| set | content | reference |
|---|---|---|
| `LC20` | lattice constants, 20 solids | measured minus zero-point expansion, as printed by Sun, Ruzsinszky, Perdew (2015) |
| `Sol62` | lattice constants, the 64 cubic solids of Zhang et al. (2018) without Pb and Th (Trepte and Voss 2022); 62 solids, by name in `data/Sol62.csv` | measured value, which has the zero-point expansion, minus the shift of PBE with phonons at each volume: exp − (PBE with − PBE without zero-point energy) |
| `Sol62-cohesive` | cohesive energies of the same solids, E_coh = mean energy of the free atoms − E0/N, E0 the minimum of the same energy curve | exp + the mean over six functionals of (static − with zero-point energy) |
| `magnetic` | moments of Fe, Co, Ni, V, Pd and of antiferromagnetic MnO, FeO, CoO, NiO, CuO at the measured geometries, no spin-orbit coupling | measured spin moments (a range where the sources differ), and published PBE and r2SCAN, from Maniar et al., arXiv:2612.08083 |
| `SCBG15` | fundamental gaps of 15 semiconductors at the measured lattice constant, scalar relativistic, no spin-orbit coupling | measured gaps of Lebeda et al. (2024) |

A set is data: its solids, structures and references are in `data/`, and the numerical settings are the same rules for all solids (`sets.py`). Each functional's table has, besides the error against the
reference, the difference to published values of the same functional per solid: all-electron PBE, and r2SCAN (self-consistent, VASP with PBE datasets) for r2SCAN-reg. With PBE that difference is the error of our
numbers and of the r2SCAN-reg pseudopotentials together. The two all-electron PBE columns of LC20 differ by 0.013 Å on average and by 0.047 Å for Cu. SCBG15's paper does not say which lattice constants it uses, so a part of a
difference in a gap can be geometry: a gap at Γ changes by about 0.05 eV for 0.01 Å in GaAs.

Any functional that the solver knows is one argument, `--functional`. The settings can be changed to test their convergence (`--ecut 1.25`, `--k 1.5`, `--span 0.03`); the records of other settings have other names
and the table, given the same options, reads only its own.

*Rules.* Cutoff: the largest recommended one of the elements' files, in steps of 20 Ry, the same along a curve. k mesh: even, Gamma-centred, spacing at most 0.08 bohr⁻¹ for metals, carbides and nitrides and 0.17
for the others. Smearing: Gaussian 0.01 Ry with the energy extrapolated to zero width; 0.001 Ry for gaps. Curve: seven points, ±5 % in a around Sol62's reference, so that LC20, whose solids are all in Sol62, and the cohesive energies need no curves of their own. Fe and Ni are spin-polarized. Gap: between the highest occupied and the lowest empty
level on Γ–X and Γ–L (steps of 0.025 · 2π/a) and on the k mesh, in the final potential; a negative one is printed as it is.

*Moments.* Every solid starts from two moments, V, Pd and CuO from none as well; the converged state of the lowest energy counts and the table shows all. Elements V to Ni take the files with 2s and 2p in the valence
(ultra-stringent), whose polarization energy of the free atom is right; the others the standard ones. The table has the integrals of m and |m| over the cell per metal atom, and for the local moment the integral of m
in spheres of two radii (`data/spheres.csv`, `run.local_moments`): Tran et al., Phys. Rev. B 102, 024407 (2020), found the larger one equal to the moment in the Bader volume. The paper of the references does not
say how it defines the local moment. CuO: collinear order of the propagation vector (1/2, 0, −1/2), eight formula units. Its published PBE moments disagree, 0.00 and 0.37, at the same geometry. Mesh: 0.08 bohr⁻¹ for all.

*Free atoms.* One atom in a cell of 14 × 15 × 16 Å, Γ, the density with the eight operations of the box, whole occupations at a fixed moment (`smearing=0 fixed=M`), with the same file and cutoff as in the solid.
Without the symmetry (`symmetry=0`) an open shell turns in the box: the energy hardly depends on the direction of the occupied orbital, and the cycle does not end. What the symmetry costs, PBE, the lowest of two to four starts
with it minus the lowest without it, the latter not converged, with energies constant to 1e-6 Ha or better over the last ten of 60 steps: Al +0.0003 eV, O (10 Å) +0.0008, V +0.0002, Ni −0.026 (no start without it found the
lowest state). An element for which it is more than 0.002 eV takes the lower state, converged from a start along the axes, and both numbers are reported. An open p or d shell with whole occupations has several self-consistent
solutions, so `data/atoms.csv` gives the moments to try and the number of starts (`seed=`); the lowest converged energy counts, and the table lists all of them. An atom that does not converge is never used. Atoms are shared by
all solids with the same file and cutoff.

*One pseudopotential file per element.* `data/atoms.csv` names the set of each element, used in all solids and in its atom (`pseudo=ladder` takes each element from its own set). Rule: the lowest of the three sets from which on the cohesive energy no longer changes.

**Moments.** `moments=Ni:0.8` gives each atom of a label its starting moment; magnetic systems have one by default, `moments=none` computes without spin. The atomic density n of an atom
with z valence electrons starts as n (1 ± m/z)/2 in the two spins, and the local exchange potential of each spin starts the cycle. The space group keeps atoms of different labels
apart. Records hold the total moment ∫(ρ↑ − ρ↓) and the absolute one ∫|ρ↑ − ρ↓|. Check: bcc Fe, PBE, a = 2.858 Å, 80 Ry, 8×8×8, Gaussian 0.02 Ry: energy within 4 µRy of Quantum
ESPRESSO, moment 2.359 in both.

## 4. The solver

The package `nonlocalxcpw`, repository nonlocalXCPW (design, equations, numerical parameters: its DESIGN.md). Until 7ea9b5a it was `xcsb.planewave` in this repository. `bench/run.py` is the only
module that uses it, besides the libxc wrapper in `pseudopotentials/validate.py`, which takes r2SCAN-reg from `xchole.benchmarks`. The hole model and metaVV10 are registered with it by `xchole.planewave` of xcHoleModelMeta.

## 5. Tests

`pytest` (laptop, under a minute; tests that need a pseudopotential file are skipped without it): cases as text, energy curves and properties from records, the sets against the means printed in their papers, the pseudopotential module, runs of a list from the
command line to the table, an error on one of several processes. The solver and the project's functionals are tested in their own repositories.
