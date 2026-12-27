"""A plane-wave Kohn-Sham solver for functionals of smeared orbital gradients (DESIGN.md, Sec. 4b): numpy or cupy, SG15 ONCV.

    crystal      cell, FFT grid, symmetry, k-points, Ewald energy, pseudopotential in plane waves
    kernels      the smeared orbital gradient and the filtered second derivatives in plane waves, with their transposes
    functionals  E_xc and its derivatives in (rho, p, t): the SCH-SI model (xchole) and point functionals (libxc)
    solver       Hamiltonian, block Davidson, self-consistency by potential mixing
    mixing       the local Thomas-Fermi preconditioner
    device       array module, FFTs, clock: all that depends on the device
"""
