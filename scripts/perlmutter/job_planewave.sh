#!/bin/bash
# The cases of the file TASKS (one per line, "SYSTEM FUNCTIONAL ECUT [k=...]", src/xcsb/bench/cases.py) on the GPUs of one allocation (runs on its node):
# one process per GPU, all on the same list; records in RUN/records. That is the faster mode for many small cases. GRIDS="4x1 2x2 ...": in place of it, each case on
# several GPUs, groups of (k, spin) states x GPUs per group; the whole list once per grid, records in RUN/records_4x1 and so on ("auto": the solver's choice for
# all GPUs). Environment: RUN, S (this repository), N (nonlocalXCPW), C (xcHoleModelMeta), TASKS; ENTRY: what runs
# the list in place of "-m xcsb", for example explore/planewave_profile/full_kernel.py (its records go to RUN/records_full_kernel); TESTS=0: no tests
# first; PROFILE="SYSTEM ECUT": explore/planewave_profile/run.py first, alone on GPU 0.
set -u
source /pscratch/sd/d/dsambit/xc_functional_dev/env.sh
export PYTHONPATH=$S/src:$N/src:$C/src XCHOLE_REFDATA=$C/refdata XCHOLE_NATIVE_BUILD=$RUN/native PYTHONDONTWRITEBYTECODE=1 XCSB_PSEUDO_DIR=$W/pseudo/sg15-1.2 NONLOCALXCPW_PSEUDO_DIR=$W/pseudo/sg15-1.2
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8
PY=$W/envs/xcdev-gpu/bin/python
mkdir -p $RUN/logs
log() { echo "$(date -Is) $*" >> $RUN/COMMITS; }
log "job ${SLURM_JOB_ID:-none} xcsb $(git -C $S rev-parse HEAD) nonlocalxcpw $(git -C $N rev-parse HEAD) xchole $(git -C $C rev-parse HEAD) host $(hostname)"
n=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -l 5 > $RUN/logs/gpu.csv & MON=$!
$PY -c "import xchole.native as n; print(n.build(gpu=True)); print(n.build(gpu=False))" > $RUN/logs/build.log 2>&1 || log "build failed"
if [ "${TESTS:-1}" = 1 ]; then
    for t in "$N tests" "$S tests/test_bench.py" "$C tests/planewave"; do
        set -- $t
        (cd $1 && CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu $PY -m pytest -q -p no:cacheprovider $2) >> $RUN/logs/tests.log 2>&1 &
    done
    wait $(jobs -p | grep -v "^$MON$")
    log "tests: $(grep -E "passed|failed|error" $RUN/logs/tests.log | tail -3 | tr "\n" ";")"
fi
if [ -n "${PROFILE:-}" ]; then
    read -r s e <<< "$PROFILE"
    CUDA_VISIBLE_DEVICES=0 $PY $S/explore/planewave_profile/run.py --system $s --ecut $e --gpu > $RUN/logs/profile.log 2>&1
    log "profile exit $?"
fi
# One rank per GPU, which sees that GPU only. The first argument: the number of ranks. MPI carries host arrays, NCCL the device arrays.
ranks() {
    local k=$1; shift
    PYTHONPATH=$PYTHONPATH:$W/envs/mpi4py_craympich MPICH_GPU_SUPPORT_ENABLED=0 srun --overlap -N1 -n $k -c 8 --gpus-per-node=$n --cpu-bind=none --kill-on-bad-exit=1 \
        bash -c 'export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID; exec "$@"' _ $PY "$@"
}
if [ -n "${GRIDS:-}" ]; then
    if [ "${TESTS:-1}" = 1 ]; then ranks $n $N/tests/parallel_cases.py --gpu > $RUN/logs/tests_parallel.log 2>&1; log "parallel tests exit $?"; fi
    for grid in $GRIDS; do
        case $grid in auto) k=$n G=;; *) k=$((${grid%x*} * ${grid#*x})) G="--grid $grid";; esac
        for again in $(seq 0 $(grep -c . $TASKS)); do                                # an error ends all ranks; the same command goes on with the next case
            ranks $k -m xcsb run --list $TASKS --out $RUN/records_$grid --gpu --mpi $G >> $RUN/logs/grid_$grid.log 2>&1 && break
        done
        log "grid $grid exit $?"
        $PY -m xcsb table $RUN/records_$grid > $RUN/table_$grid.txt 2>> $RUN/logs/build.log
    done
    kill $MON; log end; exit
fi
OUT=$RUN/records${ENTRY:+_$(basename $ENTRY .py)}
PIDS=
for g in $(seq 0 $((n - 1))); do
    ( CUDA_VISIBLE_DEVICES=$g $PY ${ENTRY:+$S/}${ENTRY:--m xcsb} run --list $TASKS --out $OUT --gpu > $RUN/logs/gpu$g.log 2>&1
      log "gpu $g exit $?" ) &
    PIDS="$PIDS $!"
done
wait $PIDS
kill $MON
$PY -m xcsb table $OUT > $RUN/table.txt 2>> $RUN/logs/build.log
log end
