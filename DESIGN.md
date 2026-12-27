# xcSolidsBench: design

Tests of exchange-correlation functionals in solids, run self-consistently (generalized Kohn-Sham) with our own plane-wave solver `xcsb.planewave`: lattice
constants, bulk moduli, surface energies, magnetic moments, band gaps. The solver is the primary and default code for every plane-wave calculation of the project.
No phonons, response, forces or stresses.

The earlier route through Quantum ESPRESSO and QEpy, its studies of retired model versions and their design are in the git history up to commit 2ee535e.

**Clean room.** The code is derived from the physics and from public sources and documentation. No code from a collaborator's fork of the model repository or from
any "scanfam" repository is read or used.

---

## 1. Layout

| part | content |
|---|---|
| `src/xcsb/planewave/` | the solver (Sec. 4) |
| `src/xcsb/bench/` | `structures.py` cells and slabs; `cases.py` named systems, a calculation as a line of text; `run.py` cases → records; `properties.py` lattice constants, surface and adsorption energies from records; `tables.py`; `eos.py` fit of an energy curve |
| `src/xcsb/__main__.py` | the command line, `python -m xcsb` |
| `src/xcsb/functional/` | functionals at one point: the contract, libxc, capped Becke-Roussel exchange (used by explorations) |
| `src/xcsb/pseudopotentials/` | generation of PBE pseudopotentials with a model core of orbitals (density and τ) and their tests |
| `src/xcsb/pseudo.py`, `pseudo/` | manifests (name, sha256) and checks of the pseudopotential files; the files themselves are never committed |
| `scripts/perlmutter/` | `launch_planewave.sh`, `job_planewave.sh`: a list of cases on one to four GPUs |
| `reports/` | finished notes, each with its data and `make.py` |
| `explore/` | explorations; they import the package read-only |
| `qe/`, `scripts/perlmutter/*qe_gpu.sh`, `build_interface.sh` | optional and unused: Quantum ESPRESSO for GPUs with a small Fortran interface, as a possible second code |
| `results/` | tables of the runs of 2026-11 with retired model versions |

Dependencies point one way: `bench` → `planewave` → `functional`. The solver, its device kernels and the mixing never name or special-case a functional, and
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
| 7 | k-point batching; several GPUs over the k-points | |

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
    python -m xcsb table DIR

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

**Definitions** (Hartree units, one spin; f_i the occupations in [0, 1] with the k weights; a = a(ρ) the width function of `xchole.core.gaussian_filter`; ψ = Ω^(−1/2) Σ_q c(q) e^{iqr}, q = k + G):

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

**metaVV10** (`metavv10.py`; model: `xchole.metavv10`, reports/metaVV10 of xcHoleModelMeta). `NAME+metaVV10(b)` adds the dispersion term to any functional. Its double
integral over the crystal, all images included, is a sum of about 60 Fourier convolutions: with c = κ/ω₀ the pair function is a product of three simple poles
in u², whose transform is analytic, and it is separated in (n, ω₀) as the filters above. A term is left out when it is below 1e-5 of the local energy density β n.
∇n in ω₀ and y is the point gradient of n; J (polarized densities only) takes the functional's own gradient and τ, so no further orbital transforms are needed.

**Transforms.** G_c ψ is formed by a 2D FFT over a₂, a₃ of the planes of the first index that the sphere fills, and one loop over planes and terms along a₁; the
transpose likewise. It is the same discrete sum as 3D FFTs. The loop's cost grows with the number of points along a₁, so the shortest lattice vector goes first.

**Compression, once per SCF step and k-point** (`System.compressed`). W is the part of H in braces, Φ the orthonormal current bands (all of them), X = WΦ, M = Φ⁺X:

    W ≈ X Φ⁺ + Φ X⁺ − Φ M Φ⁺

is hermitian and exact on Φ, so it is exact at self-consistency for every state that Φ contains; what it drops acts only between states outside Φ. The form X M⁻¹ X⁺
known from exact exchange is not used: it needs a definite M, and M is indefinite here. W is applied once per step to the nbnd bands; inside Davidson only
projections remain. Every record gives the largest residual of the bands with the uncompressed H (`full_residual`). Bands that Φ does not contain (band
structures, gaps from extra bands) need the full operator (`System.apply`) or a compression on those bands.

**Cost per band.** One application of the full H: 2 + 6M FFTs (3M to form G_c ψ, 3M for the transpose, 2 for the local part); a local meta-GGA in this code: 8. The density step:
2 + 3M FFTs, once per SCF step. ∂p/∂a and ∂t/∂a come from the same transforms with u_m′(a) in place of u_m(a).

**Adding a functional.** Solver, mixing and device kernels know no functional; everything special to a model is one object (`planewave/functionals.py`), made by a factory
`f(cell)`:

- `kernel`: the class of its orbital gradient G: `rank`, `u(a)`, `v(q2)`, `dtype`, `compress` (whether H uses the compressed form), and optionally `fitted`. Existing:
  `SmearedGradient` and `PointGradient` (rank 1; full H, double precision).
- `width(rho)`: the width of G at every grid point (ones for the point gradient).
- the call `f(spins)`: E_xc and per spin (v_ρ, v_p, v_t), from ρ, p, t, ∂p/∂a, ∂t/∂a.

A libxc functional needs one name in `FUNCTIONALS`. A model of the smeared ingredients subclasses `SmearedFunctional` and writes `energy(spins, Hn)`: E_xc and its derivatives
in (ρ, g, τ, Δρ, H) of each spin and in the filtered Hessian and gradient of the total density; the filters, the smearing and the chain rule are inherited. The factory is
passed to `System`, or entered in `FUNCTIONALS` to be known to the command line; an unknown name raises. `tests/test_planewave.py` defines one functional of
each kind inside the test and checks H against finite differences and a self-consistent run.

Not in the contract yet: point and smeared p, t in one functional (two gradient kernels), a second width (for example one of the total density), a dependence on orbitals
beyond p and t.

**Density filter.** H_ij(r) = ∫ [∂_i∂_j g_A](r − r′) ρ(r′) dr′ with A = a(r) + a(r′): exp[−q²/(4A)] = Σ_mn u_m(a(r)) K_mn(q) u_n(a(r′)) with the same construction (about 25
terms). It is evaluated on the FFT grid once per SCF step per spin density, and once for the total density (which also needs the filtered gradient).

**Reference case for another implementation:** `tests/planewave_reference.py` (definition) and `tests/data/planewave_reference.json`: fcc Al, 30 Ry, one k-point, four
orbitals given in closed form; energies by term, ρ, a, p, t and the potentials at three grid points, and H ψ at six G vectors, for PBE, r²SCAN and SCH-SI.

## 5. Tests

`pytest` (laptop, under a minute; tests that need a pseudopotential file or a GPU are skipped without it): kernels and filters against direct sums; H against finite
differences of the discrete energy, for each kind of functional and one or two spins; the compressed operator; symmetry; device against host; functionals defined inside
the test; the stored reference case; libxc derivatives; the pseudopotential module; the benchmark layer from the command line to the table.

## 6. Open questions

- Reference data: an `archive` branch in this repository (worktree `refdata/`), or the archive of xcHoleModelMeta?
- The set of 64 solids: all of them, or a subset?
- Energy curves: ±12 % in volume (closer to the minimum) or ±20 % as in Zhang et al.?
