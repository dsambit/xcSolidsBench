#!/bin/bash
# Our QE 7.6 + QEpy (eb03de77 + patches/qepy-qe76-tau-hook.patch) for NVIDIA GPUs: OpenACC / CUDA Fortran, ground state (pw) only.
# Runs on a GPU compute node from a clone of $W/xcSolidsBench.git:   bash build_qe_gpu.sh [phases: qe mpi4py qepy check]
# Before it, on the login node: the sources in $QG (QE with external/{devxlib,fox,mbd}, QEpy) and the environment $QG_ENV (a venv on
# envs/xcdev-gpu with numpy < 2.5, meson, ninja, f90wrap 0.2.16). A finished phase leaves a stamp and is skipped; a failure stops the script.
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
  sed -i -E 's/^(FFLAGS|FFLAGS_NOOPT|F90FLAGS|CFLAGS)( *=)/\1\2 -fPIC/' make.inc       # QEpy links QE's objects into Python extensions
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

phase_qepy() {
  done_ qepy && return
  cd "$QG_QEPY"
  [ "$(git rev-parse HEAD)" = eb03de776a0f898bdcf408be62caaa52d6893c59 ] || { echo "not QEpy eb03de77"; exit 1; }
  git diff --quiet && git apply "$REPO/patches/qepy-qe76-tau-hook.patch"
  git diff | cmp -s - "$REPO/patches/qepy-qe76-tau-hook.patch" || { echo "QEpy tree has foreign changes"; exit 1; }
  S=$QG/qepy-src; rm -rf "$S"; cp -r src "$S"
  # device routines (acc routine) are resolved inside one shared library, not between two: the library that calls them links their object
  for m in ks_solvers pw; do
    sed -i "s#^QEPY_LIBS = #QEPY_LIBS = $QG_QE/UtilXlib/device_helper.o #" "$S/$m/Makefile"
  done
  export qedir="$QG_QE" PYTHON=$QG_ENV/bin/python
  make -C "$S" qepy_pw
  I=$QG/install; rm -rf "$I"; mkdir -p "$I"; cp -r qepy "$I/qepy"
  cp "$S"/*.so "$I/qepy/qepylibs/"
  for d in "$S"/qepy_*; do [ -d "$d" ] && cp -r "$d" "$I/qepy/qepylibs/" || cp "$d" "$I/qepy/"; done
  cp "$S/__config__.py" "$I/qepy/"
  stamp qepy
}

phase_check() {
  cd "$QG"
  python - <<'PY'
import json, os, subprocess
from mpi4py import MPI
import numpy, qepy
from qepy.driver import Driver                                                     # noqa: F401
from qepy import qepy_pw, qepy_modules
info = dict(numpy=numpy.__version__, mpi=MPI.Get_library_version().split("\n")[0], qepy=qepy.__file__,
            compiler=subprocess.run(["nvfortran", "--version"], capture_output=True, text=True).stdout.split("\n")[1],
            extkin=hasattr(qepy_pw.qepy_mod, "qepy_set_extkin"), set_tau=hasattr(qepy_pw.qepy_mod, "qepy_set_tau"),
            gpu_build=bool(qepy_pw.check_gpu_support()))
assert info["extkin"] and info["set_tau"] and info["gpu_build"], info
json.dump(info, open(os.path.join(os.environ["QG"], "BUILD_INFO.json"), "w"), indent=1); print(json.dumps(info, indent=1))
PY
}

# every phase is its own process: set -e does not act inside a command that is tested with ||
[ "${1:-}" = --one ] && { "phase_$2"; exit 0; }
for p in ${*:-qe mpi4py qepy check}; do echo "=== $p $(date -Is)"; bash "$0" --one $p > "$QG/logs/$p.log" 2>&1 || { echo "FAILED $p"; tail -30 "$QG/logs/$p.log"; exit 1; }; done
echo "all phases done $(date -Is)"
