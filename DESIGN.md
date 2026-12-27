# xcSolidsBench: design

Tests of exchange-correlation functionals in solids, run self-consistently (generalized Kohn-Sham) with our own plane-wave solver `xcsb.planewave`: lattice
constants, bulk moduli, surface energies, magnetic moments, band gaps. The solver is the primary and default code for every plane-wave calculation of the project.
No phonons, response, forces or stresses.

In the git history: the earlier route through Quantum ESPRESSO and QEpy with its studies (up to commit 2ee535e); the Fortran interface to Quantum ESPRESSO for GPUs, the
tables of retired model versions and the explorations behind the notes on the smeared Laplacian (up to commit d851df2).

**Clean room.** The code is derived from the physics and from public sources and documentation. No code from a collaborator's fork of the model repository or from
any "scanfam" repository is read or used.

---

## 1. Layout

| part | content |
|---|---|
| `src/xcsb/planewave/` | the solver (Sec. 4) |
| `src/xcsb/bench/` | `structures.py` cells and slabs; `cases.py` named systems, a calculation as a line of text; `run.py` cases → records; `properties.py` lattice constants, surface and adsorption energies from records; `tables.py`; `eos.py` fit of an energy curve |
| `src/xcsb/__main__.py` | the command line, `python -m xcsb` |
| `src/xcsb/pseudopotentials/` | generation of PBE pseudopotentials with a model core of orbitals (density and τ) and their tests |
| `src/xcsb/pseudo.py`, `pseudo/` | manifests (name, sha256) and checks of the pseudopotential files; the files themselves are never committed |
| `scripts/perlmutter/` | `launch_planewave.sh`, `job_planewave.sh`: a list of cases on one to four GPUs |
| `reports/` | finished notes, each with its data and `make.py` |
| `explore/` | explorations; they import the package read-only |

Dependencies point one way: `bench` → `planewave`; `bench` also imports the project's functionals, `xchole.planewave`. The solver, its device kernels and the mixing never name or special-case a functional, and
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
Every functional is computed with the same PBE pseudopotentials, which each table states. Cutoff and k mesh are converged per property, and a set of energies that is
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

A case is one line, `SYSTEM FUNCTIONAL ECUT [a=] [vacuum=] [h=] [k=] [moments=] [smearing=] [tol=] [maxiter=]` (`bench/cases.py`); what is left out takes the system's or the global default. A record
`DIR/<case>.json` holds the case, the cell, the pseudopotential files with sha256, commits (a "+" marks local changes) and library versions, every iteration, the
energies, the ranges of the inputs and of the potential, the residual by shells of |q| and planar averages; no grid data. A calculation that does not converge
has a record that says so. One that stops with an error leaves a record with the error, the list goes on, and the command returns 1. A case that has a record is
not repeated; to repeat it, move the record away. Several processes can share a list: each line is locked by the process that runs it.

**Curves.** One number of the geometry can be a list or a range, `a=3.9:4.2:7`. The points of such a line run one after the other in one process, all with the smeared-gradient
kernel fitted in the first one (`kernel_from` in the record), so that the kernel's error, however small, does not vary along the curve.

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

## 4. The solver (`src/xcsb/planewave`)

### 4a. Ground state

Norm-conserving pseudopotentials (UPF 2; SG15 by default), Gamma-centred k meshes reduced by the space group, Gaussian smearing, one or two spins; numpy or cupy, the
same code (`device.py` holds all that depends on the device). Density and potentials live on the FFT grid of the sphere |q|²/2 ≤ 4 E_cut, which contains the density of the
orbitals.

**Eigenstates.** Block Davidson per k-point with the kinetic-energy preconditioner, until the residuals of the occupied states are below 1 % of the potential's residual.

**Self-consistency.** Anderson mixing of (V, v_p, v_t, ln a) with a local Thomas-Fermi preconditioner on V (`mixing.py`, a function of (cell, ρ, r)): the step x of
the residual r solves (−∇² + k²(r)) x = −∇² r, k² = 4(3ρ/π)^(1/3), by conjugate gradients. It follows from the linearized map with the response χ₀ = −k²/4π; it is
q²/(q² + k²) in the uniform gas, no damping in vacuum, and has no constant to adjust. The constant part of V, which the equation leaves open, is that of r. For two
spins it acts on their common part. V is mixed on the density sphere |q|²/2 ≤ 4 E_cut, the only part that couples two orbitals. The model sees only densities of orbitals, so ρ ≥ 0 and
τ̂ ≥ τ_W hold without any floor. Cold start: superposed atomic densities with local exchange for one diagonalization, then the functional itself.
Converged: density-weighted root mean square of the potential's residual below 1e-6 Ha.

A self-consistent value: fcc Al, 40 Ry, 4×4×4 k, r²SCAN: E = −138.413648 Ry (`python -m xcsb run "Al r2SCAN 40 k=4x4x4" --out DIR`). Second code: r²SCAN at 100 Ry in
Quantum ESPRESSO 7.6 (functional supplied from outside, same pseudopotential and k mesh) differs by 8 µRy for bulk Al and by 16 µRy per cell for the five-layer Al(111) slab.

### 4b. Smeared orbital gradients

The SCH-SI model takes Gaussian-smeared orbital gradients and Gaussian-filtered second derivatives of the density. Its potential contains an operator in which the
Gaussian's width varies from point to point: it is neither multiplicative nor diagonal in q.

**Definitions** (Hartree units, one spin; f_i the occupations in [0, 1] with the k weights; a = a(ρ) the width that the functional supplies; ψ = Ω^(−1/2) Σ_q c(q) e^{iqr}, q = k + G):

    G_c ψ(r) = Ω^(−1/2) Σ_q i q_c exp[−q²/(8 a(r))] c(q) e^{iqr},      c = x, y, z
    p_c = 2 Σ_i f_i Re ψ_i* G_c ψ_i,      t = ½ Σ_i f_i Σ_c |G_c ψ_i|²

**Separable form.** exp[−q²/(8a)] = Σ_{m=1..M} u_m(a) v_m(q²). With the quintic B-splines B_j of ln(a + A0) on fixed nodes a_n, C the matrix from node values to spline
coefficients, and P the left singular vectors (relative cutoff 1e-6) of the spline coefficients of the kernel table:

    u_m(a) = Σ_j P_mj B_j(ln(a + A0)),      v_m(q²) = Σ_n (P C)_mn exp[−q²/(8 a_n)]

M is 16 to 19 at 30 to 120 Ry (the record's `rank`); it depends on the cutoff only, not on the system. A point functional is the case M = 1, u = v = 1.

**Hamiltonian** (the exact derivative of the discrete energy; checked by finite differences in `tests/test_planewave.py`):

    H ψ = [−½∇² + V_nl + V] ψ + Σ_c { v_p,c G_c ψ + G_c⁺ [ v_p,c ψ + ½ v_t G_c ψ ] }
    G_c ψ (r) = Σ_m u_m(a(r)) FFT⁻¹[ i q_c v_m c ](r),      (G_c⁺ φ)(q) = −i q_c Σ_m v_m(q²) FFT[ u_m(a(r)) φ ](q)

v_p = ∂E/∂p and v_t = ∂E/∂t per volume. V = V_loc + V_H + v_ρ, where v_ρ contains the explicit derivative, the transposed density filters, and the width's share:
v_a = Σ_c v_p,c ∂p_c/∂a + v_t ∂t/∂a gives v_a ∂a/∂ρ.

**Fitted factors** (`SmearedGradient.fitted`). The expansion above holds for every width and wave number; one run needs only its own. After the first SCF step the kernel
gets the weights A = Σ_r ρ(r) u(a(r)) u(a(r))ᵀ and B = Σ f q² |c(q)|² v(q²) v(q²)ᵀ (both with a floor of 1e-7 of the largest weight), and keeps the leading singular vectors of
A^(1/2) B^(1/2): the best form with fewer terms for these weights. The number of terms is the smallest one whose weighted relative rms error is below 1e-6. The new factors are linear
combinations of the old ones, so they are analytic in a and H stays the exact derivative. The kernel is then fixed for the rest of the run; energies compared at the
same basis (an energy curve) take one kernel: `System(..., kernel=result["kernel"])`.

**Precision.** The smeared fields (S_m ψ, G ψ, the transpose) are in single precision, everything else, the sums over bands included, in double (`SmearedGradient.dtype`).

**VV10-type pair integrals** (`pairs.py`). ∫ Φ(r, r′) f(r′) dr′ over the crystal, all images included, for the pair function of VV10 with ω₀ and κ supplied by the functional,
is a sum of about 60 Fourier convolutions: with c = κ/ω₀ the pair function is a product of three simple poles in u², whose transform is analytic, and it is separated in (n, ω₀)
as the filters above. A term is left out when it is below 1e-5 of the local energy density. The formulas of metaVV10 are in `xchole.metavv10`, its use of this kernel in
`xchole.planewave`.

**Transforms.** G_c ψ is formed by a 2D FFT over a₂, a₃ of the planes of the first index that the sphere fills, and one loop over planes and terms along a₁; the
transpose likewise. It is the same discrete sum as 3D FFTs. The loop's cost grows with the number of points along a₁, so the shortest lattice vector goes first.

**Compression, once per SCF step and k-point** (`System.hamiltonian`). W is the part of H in braces, Φ the orthonormal current bands (all of them), X = WΦ, M = Φ⁺X:

    W ≈ X Φ⁺ + Φ X⁺ − Φ M Φ⁺

is hermitian and exact on Φ, so it is exact at self-consistency for every state that Φ contains; what it drops acts only between states outside Φ. The form X M⁻¹ X⁺
known from exact exchange is not used: it needs a definite M, and M is indefinite here. W is applied once per step to the nbnd bands; inside Davidson only
projections remain. Every record gives the largest residual of the bands with the uncompressed H (`full_residual`). Bands that Φ does not contain (band
structures, gaps from extra bands) need the full operator (`System.apply`) or a compression on those bands.

**Cost per band.** One application of the full H: 2 + 6M FFTs (3M to form G_c ψ, 3M for the transpose, 2 for the local part); a local meta-GGA in this code: 8. The density step:
2 + 3M FFTs, once per SCF step. ∂p/∂a and ∂t/∂a come from the same transforms with u_m′(a) in place of u_m(a).

**Adding a functional.** The solver, the mixing and the device kernels know no functional; everything special to a model is one object (`planewave/functionals.py`), made
by a factory `f(cell)`:

- `kernel`: the class of its orbital gradient G: `rank`, `u(a)`, `v(q2)`, `dtype`, `compress` (whether H uses the compressed form), and optionally `fitted`. Existing:
  `SmearedGradient` and `PointGradient` (rank 1; full H, double precision).
- `width(rho)`: the width of G at every grid point, up to `kernels.A_MAX` (ones for the point gradient). The functional chooses it.
- the call `f(spins)`: E_xc and per spin (v_ρ, v_p, v_t), from ρ, p, t, ∂p/∂a, ∂t/∂a. It uses `DensityFilter(cell, width)`, `PairKernel(cell, b)` and `over_points` as it needs them; they share the work
  over the processes, and every process gets the whole result.

The factory is passed to `System`, or a package makes names known when it is imported, `register(functionals={name: factory}, terms={name: make})`; a term, `NAME+TERM(numbers)`, is added to any functional. A
libxc functional needs one name in `planewave/libxc.py`. `tests/toys.py` has a functional of each kind. The hole model and metaVV10 are registered by `xchole.planewave` of xcHoleModelMeta, which the benchmark
layer imports; the solver imports nothing of xchole and runs without it (a test checks this).

Not in the contract yet: point and smeared p, t in one functional (two gradient kernels), a second width (for example one of the total density), a dependence on orbitals
beyond p and t.

**Density filter.** H_ij(r) = ∫ [∂_i∂_j g_A](r − r′) ρ(r′) dr′ with A = a(r) + a(r′): exp[−q²/(4A)] = Σ_mn u_m(a(r)) K_mn(q) u_n(a(r′)) with the same construction (about 25
terms). It is evaluated on the FFT grid once per SCF step per spin density, and once for the total density (which also needs the filtered gradient).

**Several GPUs** (`parallel.py`; one MPI process per GPU). The processes form groups. A (k, spin) state belongs to one group; the groups get them by number of plane waves, the
largest first, each to the group with the least work. The processes of a group share the bands of a state in two layouts:

- linear algebra: every process has all vectors for its own part of the plane waves, so a product of two blocks is a local product and a sum of a small matrix;
- FFT work: every process has whole vectors, dealt in turn (round robin). They are dealt anew for each block of active bands, so bands that have converged do not unbalance the load.

One Davidson expansion with n active vectors, a subspace of m vectors, N plane waves and b processes per group goes to the FFT layout and back, n N (1 − 1/b)/b numbers sent per
process each time, and sums small matrices of about n (4m + 2n + projectors + 2 bands) numbers, independent of N. Passing blocks of bands round a ring or broadcasting them costs about
(3n + 2m) N (b − 1)/b numbers instead: for b = 4, 14 times more with all bands active and m twice their number, 26 times with half of them active and m = 2.5 bands (from these formulas, not measured). The density, its smeared parts and the derivatives of the functional on
the grid are summed over all processes and held by all of them; the points of the functional and the terms of the density filters and of the pair kernel are shared over all processes. Mixing,
symmetrization and the Hartree potential are not shared: process 0 mixes and sends the result.

*Process grid.* Of the ways to write the number of processes as groups × b, with no more groups than states, the solver takes the one with the smallest
ceil(states/groups) / b × 0.75^(−log₂ b): states come first, and b grows when they do not divide well. 0.75 is the measured order of the efficiency per doubling of b.

*No deadlocks.* A choice that decides which exchanges follow, or their sizes, is made on one process and sent to all, because rounding can make processes choose differently, and even the
result of a sum need not be the same everywhere to the last bit. From process 0 come: symmetry, FFT sizes and k-points, the plane waves of a k-point, the process grid, the terms of every
separated kernel, the residual norms that select the active bands, the eigenvectors, the occupations, the mixed potential and the test of convergence. An error on one process ends all.

*Precision of the exchanges.* H of the current bands is formed anew in double precision at the start of every eigensolve; the corrections, the smeared part of H on them included, are formed and exchanged in the
precision `System.expansion`, single for a smeared kernel and double for a point functional. Current bands, eigenvalues and the density are always double.

*Measured* on one node with four A100 GPUs, means per SCF step without the first; b: GPUs per group; efficiency: time on one GPU / (GPUs × time). "Before": the xc work done by every process; its
runs were on other nodes, whose speed differs by up to 8 %. Al(111), 5 layers, 100 Ry: 14 k-points, 33 bands. Xe/Cu(111), 60 Ry: 2 k-points, 261 bands, stopped after 5 steps. Cu(111) √3×√3, 7 layers,
60 Ry: 2 k-points, converged. Jobs 64004133, 64004589 (before) and 64005333 (after); tables by `explore/planewave_parallel/table.py`.

| case | groups x b | step s before | after | efficiency before | after | eigen | fields | xc before | after | GB per GPU | run s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Al111x5 SCH-SI 100 | 1x1 | 1.495 | 1.470 | 1.00 | 1.00 | 0.972 | 0.343 | 0.154 | 0.154 | 6.9 | 26.9 |
| Al111x5 SCH-SI 100 | 2x1 | 0.858 | 0.795 | 0.87 | 0.92 | 0.511 | 0.188 | 0.155 | 0.097 | 3.8 | 18.0 |
| Al111x5 SCH-SI 100 | 1x2 | 1.118 | 1.050 | 0.67 | 0.70 | 0.755 | 0.199 | 0.158 | 0.096 | 3.4 | 22.0 |
| Al111x5 SCH-SI 100 | 4x1 | 0.601 | 0.498 | 0.62 | 0.74 | 0.310 | 0.119 | 0.160 | 0.069 | 3.9 | 14.7 |
| Al111x5 SCH-SI 100 | 2x2 | 0.686 | 0.604 | 0.54 | 0.61 | 0.421 | 0.114 | 0.157 | 0.069 | 2.2 | 16.3 |
| Al111x5 SCH-SI 100 | 1x4 | 0.907 | 0.826 | 0.41 | 0.44 | 0.638 | 0.122 | 0.156 | 0.066 | 2.1 | 19.6 |
| Al111x5 r2SCAN 100 | 1x1 | 1.129 | 1.116 | 1.00 | 1.00 | 0.904 | 0.117 | 0.101 | 0.095 | 2.6 | 12.8 |
| Al111x5 r2SCAN 100 | 2x1 | 0.637 | 0.581 | 0.89 | 0.96 | 0.469 | 0.064 | 0.105 | 0.048 | 2.4 | 6.9 |
| Al111x5 r2SCAN 100 | 1x2 | 0.859 | 0.810 | 0.66 | 0.69 | 0.688 | 0.073 | 0.111 | 0.048 | 1.7 | 9.7 |
| Al111x5 r2SCAN 100 | 4x1 | 0.443 | 0.398 | 0.64 | 0.70 | 0.282 | 0.039 | 0.101 | 0.077 | 2.4 | 5.0 |
| Al111x5 r2SCAN 100 | 2x2 | 0.528 | 0.455 | 0.53 | 0.61 | 0.369 | 0.040 | 0.109 | 0.046 | 1.4 | 5.7 |
| Al111x5 r2SCAN 100 | 1x4 | 0.709 | 0.659 | 0.40 | 0.42 | 0.573 | 0.043 | 0.120 | 0.043 | 1.1 | 8.7 |
| Xe-Cu111 SCH-SI 60 | 1x1 | 2.621 | 2.514 | 1.00 | 1.00 | 1.554 | 0.685 | 0.273 | 0.275 | 10.7 | 22.8 |
| Xe-Cu111 SCH-SI 60 | 2x1 | 1.417 | 1.296 | 0.92 | 0.97 | 0.794 | 0.349 | 0.271 | 0.153 | 9.6 | 14.8 |
| Xe-Cu111 SCH-SI 60 | 1x2 | 1.482 | 1.359 | 0.88 | 0.92 | 0.846 | 0.357 | 0.273 | 0.157 | 9.3 | 15.5 |
| Xe-Cu111 SCH-SI 60 | 2x2 | 0.906 | 0.709 | 0.72 | 0.89 | 0.441 | 0.182 | 0.274 | 0.086 | 8.9 | 11.3 |
| Xe-Cu111 SCH-SI 60 | 1x4 | 0.965 | 0.773 | 0.68 | 0.81 | 0.478 | 0.192 | 0.278 | 0.103 | 6.4 | 12.4 |
| Xe-Cu111 r2SCAN 60 | 1x1 | 1.536 | 1.527 | 1.00 | 1.00 | 1.120 | 0.210 | 0.197 | 0.197 | 8.7 | 10.7 |
| Xe-Cu111 r2SCAN 60 | 2x1 | 0.888 | 0.763 | 0.86 | 1.00 | 0.562 | 0.108 | 0.209 | 0.092 | 7.7 | 5.6 |
| Xe-Cu111 r2SCAN 60 | 1x2 | 0.948 | 0.823 | 0.81 | 0.93 | 0.622 | 0.110 | 0.210 | 0.092 | 5.4 | 6.2 |
| Xe-Cu111 r2SCAN 60 | 2x2 | 0.597 | 0.432 | 0.64 | 0.88 | 0.317 | 0.058 | 0.215 | 0.057 | 5.3 | 3.5 |
| Xe-Cu111 r2SCAN 60 | 1x4 | 0.653 | 0.473 | 0.59 | 0.81 | 0.353 | 0.058 | 0.214 | 0.062 | 5.2 | 4.2 |
| Cu111r3x7 SCH-SI 60 | 1x1 |  | 2.328 |  | 1.00 | 1.414 | 0.640 |  | 0.274 | 12.1 | 50.1 |
| Cu111r3x7 SCH-SI 60 | 2x1 |  | 1.196 |  | 0.97 | 0.715 | 0.327 |  | 0.154 | 9.5 | 29.1 |
| Cu111r3x7 SCH-SI 60 | 1x2 |  | 1.269 |  | 0.92 | 0.775 | 0.338 |  | 0.156 | 9.4 | 30.8 |
| Cu111r3x7 SCH-SI 60 | 2x2 |  | 0.657 |  | 0.89 | 0.395 | 0.174 |  | 0.087 | 8.9 | 19.5 |
| Cu111r3x7 SCH-SI 60 | 1x4 |  | 0.736 |  | 0.79 | 0.449 | 0.187 |  | 0.100 | 8.3 | 22.0 |

For these cases the number of steps is the same on all grids, and converged energies agree to 3e-8 Ry per cell. In single precision the smeared fields scatter the energy by about 1e-8 Ha; with a double-precision kernel several
processes agree with one to 1e-13 Ha in a small test.

What limits the scaling: on the small slab, sharing bands, the eigenproblems of the subspace and the start of many small device kernels, which do not shrink with b (their separate shares are estimated); sharing k-points, 14 states on 4 groups (at most
88 %) and the wait for the slowest group. On the larger cells what remains is small. In a whole SCH-SI run the first step, 7 to 9 s, and the set-up do not get faster with more GPUs; most of the first step is spent in the xc part, probably on compilation (not separated).

Single precision in the expansion does not change energies, steps or residuals. For point functionals it would save 14 to 17 % of the eigensolver's time on slabs and none on Ni; they stay in double precision.

## 5. Tests

`pytest` (laptop, under a minute; tests that need a pseudopotential file or a GPU are skipped without it): kernels and filters against direct sums; H against finite
differences of the discrete energy, for each kind of functional and one or two spins; the pair kernel against a direct sum; the compressed operator; symmetry; device against host; several
processes against one, with every exchange compared between the processes before it starts, and sums that differ between them (`tests/checked.py`); the tests of the hole model in the solver are in xcHoleModelMeta, `tests/planewave`; libxc derivatives; the pseudopotential module; the benchmark layer from the command line to the table.

## 6. Open questions

- Reference data: an `archive` branch in this repository (worktree `refdata/`), or the archive of xcHoleModelMeta?
- The set of 64 solids: all of them, or a subset?
- Energy curves: ±12 % in volume (closer to the minimum) or ±20 % as in Zhang et al.?
