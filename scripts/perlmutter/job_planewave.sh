#!/bin/bash
# The plane-wave solver xcsb.planewave on the GPUs of one allocation (runs on its node): every line of TASKS "SYSTEM FUNCTIONAL ECUT [fixed|full]" is one process on
# one GPU (fixed: with the earlier mixing filter, explore/planewave_profile/fixed_filter.py; full: general kernel in double precision, full_kernel.py); the GPUs work through the list side by side. Environment: RUN, S (this repository), C (xcHoleModelMeta), TASKS.
set -u
source /pscratch/sd/d/dsambit/xc_functional_dev/env.sh
export PYTHONPATH=$S/src:$C/src XCHOLE_REFDATA=$C/refdata XCHOLE_NATIVE_BUILD=$RUN/native PYTHONDONTWRITEBYTECODE=1 XCSB_PSEUDO_DIR=$W/pseudo/sg15-1.2
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8
PY=$W/envs/xcdev-gpu/bin/python
mkdir -p $RUN/logs $RUN/records
log() { echo "$(date -Is) $*" >> $RUN/COMMITS; }
log "job ${SLURM_JOB_ID:-none} xcsb $(git -C $S rev-parse HEAD) xchole $(git -C $C rev-parse HEAD) host $(hostname)"
n=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -l 5 > $RUN/logs/gpu.csv & MON=$!
$PY -c "import xchole.native as n; print(n.build(gpu=True)); print(n.build(gpu=False))" > $RUN/logs/build.log 2>&1 || log "build failed"
if [ "${TESTS:-1}" = 1 ]; then
    (cd $S && CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu $PY -m pytest -q -p no:cacheprovider tests/test_planewave.py) > $RUN/logs/tests.log 2>&1
    log "tests: $(tail -1 $RUN/logs/tests.log)"
fi
if [ -n "${PROFILE:-}" ]; then                                 # PROFILE="SYSTEM ECUT": explore/planewave_profile first, alone on GPU 0
    read -r s e <<< "$PROFILE"
    CUDA_VISIBLE_DEVICES=0 $PY $S/explore/planewave_profile/run.py --system $s --ecut $e --gpu > $RUN/logs/profile.log 2>&1
    log "profile exit $?"
fi
Q=$RUN/queue; grep . $TASKS > $Q
next() { ( flock 9; head -1 $Q; sed -i 1d $Q ) 9> $Q.lock; }
PIDS=
for g in $(seq 0 $((n - 1))); do
    ( while read -r s f e x < <(next) && [ -n "${s:-}" ]; do
          case ${x:-} in fixed) what=$S/explore/planewave_profile/fixed_filter.py;; full) what=$S/explore/planewave_profile/full_kernel.py;; eig-*) export VARIANT=${x#eig-}; what=$S/explore/planewave_profile/eigenproblem.py;; *) what="-m xcsb.planewave";; esac
          t=${s}_${f}_$e${x:+_$x}
          CUDA_VISIBLE_DEVICES=$g timeout ${LIMIT:-1500} $PY $what --system $s --functional $f --ecut $e --out $RUN/records${x:+_$x} --gpu \
              > $RUN/logs/$t.log 2>&1
          log "gpu $g planewave $t exit $?: $(tail -1 $RUN/logs/$t.log | cut -c1-200)"
      done ) &
    PIDS="$PIDS $!"
done
wait $PIDS
kill $MON
log end
