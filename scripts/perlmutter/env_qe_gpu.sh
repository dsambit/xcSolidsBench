# source this on Perlmutter before building or running our QE + QEpy for NVIDIA GPUs (build_qe_gpu.sh). Every write stays inside $W.
export W=/pscratch/sd/d/dsambit/xc_functional_dev
export HOME=$W/.home XDG_CACHE_HOME=$W/.cache PIP_CACHE_DIR=$W/.cache/pip TMPDIR=$W/tmp MPLCONFIGDIR=$W/.cache/mpl
export QG=$W/build/xcsb-gpu                       # sources, logs and the installed Python package
export QG_QE=$QG/q-e-7.6 QG_QEPY=$QG/qepy-eb03de77 QG_ENV=$W/envs/xcsb-gpu
export XCSB_PSEUDO_DIR=$W/pseudo/sg15-1.2 JAX_ENABLE_X64=1
mkdir -p $QG/logs $TMPDIR
_f=$-; set +eu                                    # the module scripts are not 'set -eu' clean
type module >/dev/null 2>&1 || source /etc/profile
module load gpu PrgEnv-nvidia >/dev/null 2>&1
module load nvidia/25.9 cudatoolkit/13.0 craype-accel-nvidia80 cray-fftw >/dev/null 2>&1      # the versions of NERSC's own GPU build of QE
case $_f in *e*) set -e;; esac; case $_f in *u*) set -u;; esac; unset _f
export MPICH_GPU_SUPPORT_ENABLED=1
export PATH=$QG_ENV/bin:$PATH PYTHONPATH=$QG/install${PYTHONPATH:+:$PYTHONPATH}
