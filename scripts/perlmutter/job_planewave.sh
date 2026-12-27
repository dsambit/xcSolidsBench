#!/bin/bash
# The cases of the file TASKS (one per line, "SYSTEM FUNCTIONAL ECUT [k=...]", src/xcsb/bench/cases.py) on the GPUs of one allocation (runs on its node):
# one process per GPU, all on the same list; records in RUN/records. Environment: RUN, S (this repository), C (xcHoleModelMeta), TASKS; ENTRY: what runs
# the list in place of "-m xcsb", for example explore/planewave_profile/full_kernel.py (its records go to RUN/records_full_kernel); TESTS=0: no tests
# first; PROFILE="SYSTEM ECUT": explore/planewave_profile/run.py first, alone on GPU 0.
set -u
source /pscratch/sd/d/dsambit/xc_functional_dev/env.sh
export PYTHONPATH=$S/src:$C/src XCHOLE_REFDATA=$C/refdata XCHOLE_NATIVE_BUILD=$RUN/native PYTHONDONTWRITEBYTECODE=1 XCSB_PSEUDO_DIR=$W/pseudo/sg15-1.2
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8
PY=$W/envs/xcdev-gpu/bin/python
mkdir -p $RUN/logs
log() { echo "$(date -Is) $*" >> $RUN/COMMITS; }
log "job ${SLURM_JOB_ID:-none} xcsb $(git -C $S rev-parse HEAD) xchole $(git -C $C rev-parse HEAD) host $(hostname)"
n=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -l 5 > $RUN/logs/gpu.csv & MON=$!
$PY -c "import xchole.native as n; print(n.build(gpu=True)); print(n.build(gpu=False))" > $RUN/logs/build.log 2>&1 || log "build failed"
if [ "${TESTS:-1}" = 1 ]; then
    (cd $S && CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu $PY -m pytest -q -p no:cacheprovider tests/test_planewave.py tests/test_bench.py) > $RUN/logs/tests.log 2>&1
    log "tests: $(tail -1 $RUN/logs/tests.log)"
fi
if [ -n "${PROFILE:-}" ]; then
    read -r s e <<< "$PROFILE"
    CUDA_VISIBLE_DEVICES=0 $PY $S/explore/planewave_profile/run.py --system $s --ecut $e --gpu > $RUN/logs/profile.log 2>&1
    log "profile exit $?"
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
