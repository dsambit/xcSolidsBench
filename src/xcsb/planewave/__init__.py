"""A plane-wave Kohn-Sham solver for point functionals and functionals of smeared orbital gradients (DESIGN.md, Sec. 4): numpy or cupy, norm-conserving pseudopotentials.

    crystal      cell, FFT grid, symmetry, k-points, Ewald energy, pseudopotential in plane waves
    functionals  E_xc and its derivatives in (rho, p, t): libxc, and the names other packages register
    libxc        PBE, r2SCAN, TPSS at a set of points
    kernels      smeared orbital gradients and filtered second derivatives of the density, as sums of separable terms (splines)
    pairs        the double integral of VV10-type functionals
    solver       Hamiltonian, block Davidson, self-consistency by potential mixing
    mixing       the local Thomas-Fermi preconditioner
    device       array module, FFTs, clock: all that depends on the device
"""
