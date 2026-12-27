#!/bin/bash
# QE 7.6 for NVIDIA GPUs (OpenACC / CUDA Fortran), ground state (pw) only, as position-independent code for our Python interface.
# Runs on a GPU compute node from a clone of $W/xcSolidsBench.git:   bash build_qe_gpu.sh [phases: qe mpi4py]
# Before it, on the login node: the sources in $QG (QE with external/{devxlib,fox,mbd}) and the environment $QG_ENV (a venv on envs/xcdev-gpu). A finished phase leaves a stamp and is skipped; a failure stops the script.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
source "$REPO/scripts/perlmutter/env_qe_gpu.sh"
NP=${NP:-32}
stamp() { echo "$(date -Is) $(git -C "$REPO" rev-parse HEAD)" > "$QG/.done_$1"; }
done_() { [ -f "$QG/.done_$1" ] && echo "$1: done before"; }

phase_qe() {
  done_ qe && return
  cd "$QG_QE"
  [ "$(git rev-parse HEAD)" = 9f93ddec427d2b9a45bb72d828c6d324f62fcabd ] || { echo "not qe-7.6"; exit 1; }
  export BLAS_LIBS=" " LAPACK_LIBS=" "                      # the compiler wrapper links cray-libsci
  export FFT_LIBS="-L${FFTW_DIR} -lfftw3_omp -lfftw3" FFTW_INCLUDE="${FFTW_INC}"
  ./configure MPIF90=ftn F90=nvfortran CC=cc --enable-openmp --with-scalapack=no --with-cuda="$CUDA_HOME" --with-cuda-cc=80 \
      --with-cuda-runtime=13.0 --with-cuda-mpi=yes
  sed -i -E 's/^(FFLAGS|FFLAGS_NOOPT|F90FLAGS|CFLAGS)( *=)/\1\2 -fPIC/' make.inc       # QE's objects go into a shared library
  grep -q -- "-D__CUDA" make.inc && [ "$(grep -cE '^(FFLAGS|FFLAGS_NOOPT|F90FLAGS|CFLAGS) *= -fPIC' make.inc)" = 4 ] || { echo "make.inc: unexpected"; exit 1; }
  make -j"$NP" pw
  test -x bin/pw.x
  stamp qe
}

phase_mpi4py() {
  done_ mpi4py && return
  CC=cc MPICC="cc -shared" python -m pip install --no-binary=mpi4py --no-cache-dir mpi4py
  stamp mpi4py
}

# every phase is its own process: set -e does not act inside a command that is tested with ||
[ "${1:-}" = --one ] && { "phase_$2"; exit 0; }
for p in ${*:-qe mpi4py}; do echo "=== $p $(date -Is)"; bash "$0" --one $p > "$QG/logs/$p.log" 2>&1 || { echo "FAILED $p"; tail -30 "$QG/logs/$p.log"; exit 1; }; done
echo "all phases done $(date -Is)"
