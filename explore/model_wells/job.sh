#!/bin/bash
# The lines of TASKS (a script of this folder and its arguments) on the GPUs of one allocation, each GPU the next free line; output RUN/out/<line number>.jsonl.
# Launched by scripts/perlmutter/launch_planewave.sh with JOB=explore/model_wells/job.sh.
set -u
source /pscratch/sd/d/dsambit/xc_functional_dev/env.sh
export PYTHONPATH=$S/src:$N/src:$C/src XCHOLE_REFDATA=$C/refdata XCHOLE_NATIVE_BUILD=$RUN/native PYTHONDONTWRITEBYTECODE=1 XCSB_PSEUDO_DIR=$W/pseudo
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8
PY=$W/envs/xcdev-gpu/bin/python
mkdir -p $RUN/out $RUN/logs
$PY -c "import xchole.native as n; print(n.build(gpu=True)); print(n.build(gpu=False))" > $RUN/logs/build.log 2>&1
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -l 5 > $RUN/logs/gpu.csv & MON=$!
n=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
PIDS=
for g in $(seq 0 $((n - 1))); do
    ( i=0
      while read -r line; do
          i=$((i + 1))
          mkdir $RUN/out/$i.lock 2> /dev/null || continue
          (cd $S/explore/model_wells && CUDA_VISIBLE_DEVICES=$g $PY -W ignore $line > $RUN/out/$i.jsonl 2> $RUN/logs/$i.log); e=$?
          echo "$(date -Is) gpu $g line $i exit $e: $line" >> $RUN/COMMITS
      done < $TASKS ) &
    PIDS="$PIDS $!"
done
wait $PIDS
kill $MON
