#!/bin/bash
# The interface qe/xcsb_qe.f90 and QE's libraries (build_qe_gpu.sh) as one shared library $QG/libxcsb_qe.so. One file: fine on a login node.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
source "$REPO/scripts/perlmutter/env_qe_gpu.sh"
D=$QG/interface; mkdir -p "$D"; cd "$D"
cat > Makefile <<'M'
include $(QG_QE)/make.inc
Q = $(QG_QE)
MODFLAGS = $(BASEMOD_FLAGS) $(MOD_FLAG)$(Q)/PW/src $(MOD_FLAG)$(Q)/KS_Solvers $(MOD_FLAG)$(Q)/dft-d3
LIBS = $(Q)/PW/src/libpw.a $(Q)/KS_Solvers/libks_solvers.a $(Q)/dft-d3/libdftd3qe.a $(BASEMODS)
$(QG)/libxcsb_qe.so: xcsb_qe.o $(LIBS)
	$(LD) -shared -fPIC $(LDFLAGS) -o $@.part xcsb_qe.o -Wl,--start-group $(LIBS) -Wl,--end-group $(QELIBS) && mv $@.part $@
xcsb_qe.o: $(SRC)
	$(MPIF90) $(F90FLAGS) -c $(SRC) -o $@
M
make SRC="$REPO/qe/xcsb_qe.f90"
nm -D --defined-only "$QG/libxcsb_qe.so" | grep -E " T xq_" || { echo "no entry points"; exit 1; }
