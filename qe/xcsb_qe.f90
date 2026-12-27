! QE 7.6 as an engine for our self-consistency loop: orbitals of a given potential (c_bands) and the density of the orbitals (sum_band), on
! the GPU. Hartree and xc potentials, mixing and the total energy are the caller's (Python, ctypes: src/xcsb/qe.py). Units of QE: Ry, bohr.
! Fields are whole-grid arrays (n1 n2 n3, nspin) on the first rank of a pool, in Fortran order; spin channels up, down (nspin 2) or the total (1).
! The input must name a meta-GGA (input_dft = 'TPSS'), so that QE allocates and applies the potential of tau; its xc enters the start only.
MODULE xcsb_qe
  USE iso_c_binding, ONLY : c_int, c_double, c_char, c_null_char
  USE kinds,         ONLY : DP
  IMPLICIT NONE
CONTAINS

  SUBROUTINE xq_start( comm, nk, file ) BIND(C)
    ! QE's own start: input, symmetry, k points, pseudopotentials, starting orbitals. comm: Fortran handle; nk: number of k-point pools
    USE command_line_options, ONLY : set_command_line
    USE mp_global,            ONLY : mp_startup
    USE environment,          ONLY : environment_start
    USE read_input,           ONLY : read_input_file
    USE check_stop,           ONLY : check_stop_init
    INTEGER(c_int), VALUE, INTENT(IN) :: comm, nk
    CHARACTER(kind=c_char), INTENT(IN) :: file(*)
    CHARACTER(len=256) :: name
    INTEGER :: i
    name = ' '
    DO i = 1, 256
       IF ( file(i) == c_null_char ) EXIT
       name(i:i) = file(i)
    ENDDO
    CALL set_command_line( npool = nk )
    CALL mp_startup( my_world_comm = comm )
    CALL environment_start( 'PWSCF' )
    CALL read_input_file( 'PW', name )
    CALL iosys()
    CALL check_stop_init()
    CALL setup()
    CALL init_run()
  END SUBROUTINE

  SUBROUTINE xq_sizes( n ) BIND(C)
    ! n1, n2, n3, nspin, bands, k points (all pools; both spins), k points of this pool, 1 on the rank that holds the whole-grid fields
    USE fft_base,         ONLY : dfftp
    USE lsda_mod,         ONLY : nspin
    USE wvfct,            ONLY : nbnd
    USE klist,            ONLY : nks, nkstot
    USE noncollin_module, ONLY : noncolin
    USE gvecs,            ONLY : doublegrid
    USE uspp,             ONLY : okvan
    INTEGER(c_int), INTENT(OUT) :: n(8)
    IF ( noncolin .OR. doublegrid .OR. okvan ) CALL errore( 'xq_sizes', 'collinear, one grid, norm-conserving only', 1 )
    IF ( dfftp%nr1x /= dfftp%nr1 .OR. dfftp%nr2x /= dfftp%nr2 .OR. dfftp%nr3x /= dfftp%nr3 ) CALL errore( 'xq_sizes', 'padded grid', 1 )
    n = [ dfftp%nr1, dfftp%nr2, dfftp%nr3, nspin, nbnd, nkstot, nks, MERGE( 1, 0, dfftp%mype == dfftp%root ) ]
  END SUBROUTINE

  SUBROUTINE xq_constants( x ) BIND(C)
    ! volume, electrons, Ewald energy
    USE cell_base,     ONLY : at, bg, alat, omega
    USE ions_base,     ONLY : nat, ntyp => nsp, ityp, tau, zv
    USE gvect,         ONLY : ngm, gstart, g, gg, gcutm
    USE vlocal,        ONLY : strf
    USE klist,         ONLY : nelec
    USE control_flags, ONLY : gamma_only
    REAL(c_double), INTENT(OUT) :: x(3)
    REAL(DP), EXTERNAL :: ewald
    x = [ omega, nelec, ewald( alat, nat, ntyp, ityp, zv, at, bg, tau, omega, g, gg, ngm, gcutm, gstart, gamma_only, strf ) ]
  END SUBROUTINE

  SUBROUTINE xq_local( v ) BIND(C)
    ! the local pseudopotential
    USE scf,         ONLY : vltot
    USE fft_base,    ONLY : dfftp
    USE scatter_mod, ONLY : gather_grid
    REAL(c_double), INTENT(INOUT) :: v(*)
    CALL gather_grid( dfftp, vltot, v(1:dfftp%nr1x*dfftp%nr2x*dfftp%nr3x) )
  END SUBROUTINE

  SUBROUTINE xq_potential( n, ns, vr, vt ) BIND(C)
    ! vr: Hartree + xc (the local pseudopotential is added here); vt: dE_xc/dtau per spin, tau = (1/2) sum f |grad psi|^2 in Hartree units
    USE scf,         ONLY : v, vrs, vltot, kedtau
    USE fft_base,    ONLY : dfftp
    USE scatter_mod, ONLY : scatter_grid
    USE gvecs,       ONLY : doublegrid
    INTEGER(c_int), VALUE, INTENT(IN) :: n, ns
    REAL(c_double), INTENT(IN) :: vr(n, ns), vt(n, ns)
    INTEGER :: is
    DO is = 1, ns
       CALL scatter_grid( dfftp, vr(:,is), v%of_r(:,is) )
       CALL scatter_grid( dfftp, vt(:,is), v%kin_r(:,is) )
    ENDDO
    CALL set_vrs( vrs, vltot, v%of_r, kedtau, v%kin_r, dfftp%nnr, ns, doublegrid )
  END SUBROUTINE

  SUBROUTINE xq_bands( iter, tol ) BIND(C)
    ! QE's iterative diagonalization at every k point from the present orbitals; tol: on the eigenvalues, Ry
    USE control_flags, ONLY : ethr
    USE wvfct,         ONLY : et, nbnd
    USE klist,         ONLY : nks, nkstot
    INTEGER(c_int), VALUE, INTENT(IN) :: iter
    REAL(c_double), VALUE, INTENT(IN) :: tol
    ethr = tol
    CALL c_bands( iter )
    CALL poolrecover( et, nbnd, nkstot, nks )
  END SUBROUTINE

  SUBROUTINE xq_density( n, ns, rho_out, tau_out, x ) BIND(C)
    ! occupations and the symmetrized density of the orbitals; tau_out: sum f |grad psi|^2; x: band energy, smearing energy, Fermi level(s)
    USE scf,         ONLY : rho
    USE fft_base,    ONLY : dfftp
    USE scatter_mod, ONLY : gather_grid
    USE ener,        ONLY : eband, demet, ef, ef_up, ef_dw
    USE klist,       ONLY : two_fermi_energies
    INTEGER(c_int), VALUE, INTENT(IN) :: n, ns
    REAL(c_double), INTENT(INOUT) :: rho_out(n, ns), tau_out(n, ns)
    REAL(c_double), INTENT(OUT) :: x(4)
    REAL(DP), ALLOCATABLE :: a(:)
    INTEGER :: is
    CALL sum_band()
    ALLOCATE( a(dfftp%nnr) )
    DO is = 1, ns
       IF ( ns == 1 ) THEN
          a = rho%of_r(:,1)
       ELSE                                                 ! QE holds the total and the magnetization
          a = 0.5_DP * ( rho%of_r(:,1) + ( 3 - 2 * is ) * rho%of_r(:,2) )
       ENDIF
       CALL gather_grid( dfftp, a, rho_out(:,is) )
       CALL gather_grid( dfftp, rho%kin_r(:,is), tau_out(:,is) )
    ENDDO
    x = [ eband, demet, MERGE( ef_up, ef, two_fermi_energies ), MERGE( ef_dw, ef, two_fermi_energies ) ]
  END SUBROUTINE

  SUBROUTINE xq_spectrum( nb, nk, e, w, k, wk_out, spin ) BIND(C)
    ! eigenvalues (Ry), occupation weights, k points (Cartesian, 2 pi / alat), their weights and spins, of all pools
    USE wvfct,    ONLY : et, wg, nbnd
    USE klist,    ONLY : nks, nkstot, xk, wk
    USE lsda_mod, ONLY : isk
    INTEGER(c_int), VALUE, INTENT(IN) :: nb, nk
    REAL(c_double), INTENT(OUT) :: e(nb, nk), w(nb, nk), k(3, nk), wk_out(nk)
    INTEGER(c_int), INTENT(OUT) :: spin(nk)
    e = et(:,1:nk)                                          ! collected by xq_bands
    w = 0; k = 0; wk_out = 0; spin = 0
    w(:,1:nks) = wg(:,1:nks); k(:,1:nks) = xk(:,1:nks); wk_out(1:nks) = wk(1:nks); spin(1:nks) = isk(1:nks)
    CALL poolrecover( w, nbnd, nkstot, nks )
    CALL poolrecover( k, 3, nkstot, nks )
    CALL poolrecover( wk_out, 1, nkstot, nks )
    CALL ipoolrecover( spin, 1, nkstot, nks )
  END SUBROUTINE

END MODULE xcsb_qe
