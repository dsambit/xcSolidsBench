#!/bin/bash
# precision.py on the cases of TASKS, one GPU each, at most four (environment of scripts/perlmutter/launch_planewave.sh: RUN, S, C, TASKS).
set -u
W=/pscratch/sd/d/dsambit/xc_functional_dev
source $W/env.sh
export PYTHONPATH=$S/src:$N/src:$C/src XCHOLE_REFDATA=$C/refdata XCHOLE_NATIVE_BUILD=$RUN/native PYTHONDONTWRITEBYTECODE=1 XCSB_PSEUDO_DIR=$W/pseudo/sg15-1.2
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8
PY=$W/envs/xcdev-gpu/bin/python; mkdir -p $RUN/logs
$PY -c "import xchole.native as n; print(n.build(gpu=True)); print(n.build(gpu=False))" > $RUN/logs/build.log 2>&1
echo "$(date -Is) job ${SLURM_JOB_ID:-none} xcsb $(git -C $S rev-parse HEAD) xchole $(git -C $C rev-parse HEAD)" >> $RUN/COMMITS
g=0
while read -r line; do
    [ -n "$line" ] || continue
    name=$(echo "$line" | tr -c 'A-Za-z0-9\n-' '_')
    ( CUDA_VISIBLE_DEVICES=$g timeout 900 $PY $S/explore/planewave_parallel/precision.py --gpu "$line" > $RUN/logs/$name.log 2>&1; echo "$(date -Is) $name exit $?" >> $RUN/COMMITS ) &
    g=$((g + 1))
done < $TASKS
wait
