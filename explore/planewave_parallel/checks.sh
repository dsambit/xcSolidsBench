#!/bin/bash
# destroy.py, parallel_cases.py of nonlocalXCPW three times, then seeds.py on the cases of TASKS, four starts per GPU (environment of scripts/perlmutter/launch_planewave.sh).
set -u
W=/pscratch/sd/d/dsambit/xc_functional_dev
source $W/env.sh
export PYTHONPATH=$S/src:$N/src:$C/src XCHOLE_REFDATA=$C/refdata XCHOLE_NATIVE_BUILD=$RUN/native PYTHONDONTWRITEBYTECODE=1 XCSB_PSEUDO_DIR=$W/pseudo/sg15-1.2
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8
PY=$W/envs/xcdev-gpu/bin/python; mkdir -p $RUN/logs
log() { echo "$(date -Is) $*" >> $RUN/COMMITS; }
log "job ${SLURM_JOB_ID:-none} xcsb $(git -C $S rev-parse HEAD) xchole $(git -C $C rev-parse HEAD)"
$PY -c "import xchole.native as n; print(n.build(gpu=True)); print(n.build(gpu=False))" > $RUN/logs/build.log 2>&1
go() {
    local name=$1; shift
    PYTHONPATH=$PYTHONPATH:$W/envs/mpi4py_craympich MPICH_GPU_SUPPORT_ENABLED=0 timeout 150 srun --overlap -N1 -n4 -c 8 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=1 \
        bash -c 'export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID; exec "$@"' _ $PY "$@" > $RUN/logs/$name.log 2>&1
    log "$name exit $?"
}
for i in 1 2 3; do go cases$i $N/tests/parallel_cases.py --gpu; done
while read -r line; do
    [ -n "$line" ] || continue
    for g in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$g timeout 400 $PY $S/explore/planewave_parallel/seeds.py --gpu "$line" $g $((g + 4)) $((g + 8)) $((g + 12)) >> $RUN/logs/seeds$g.log 2>&1 &
    done
    wait
done < $TASKS
log "seeds done"
go destroy $S/explore/planewave_parallel/destroy.py
