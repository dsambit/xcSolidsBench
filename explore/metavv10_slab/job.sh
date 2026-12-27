#!/bin/bash
# The variants of variants.py on the four GPUs of a node (environment of scripts/perlmutter/job_planewave.sh: RUN, S, C).
set -u
W=/pscratch/sd/d/dsambit/xc_functional_dev
source $W/env.sh
export PYTHONPATH=$S/src:$C/src XCHOLE_REFDATA=$C/refdata XCHOLE_NATIVE_BUILD=$RUN/native PYTHONDONTWRITEBYTECODE=1 XCSB_PSEUDO_DIR=$W/pseudo/sg15-1.2
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8
PY=$W/envs/xcdev-gpu/bin/python; mkdir -p $RUN/logs
$PY -c "import xchole.native as n; print(n.build(gpu=True)); print(n.build(gpu=False))" > $RUN/logs/build.log 2>&1
r() { local g=$1 gate=$2 eta=$3 f=$4; local tag=${f%%+*}_$gate$eta
      echo "Al111x5 $f 100" > $RUN/list_$tag
      CUDA_VISIBLE_DEVICES=$g timeout 300 $PY $S/explore/metavv10_slab/variants.py $gate $eta $RUN/list_$tag $RUN/$tag gpu > $RUN/logs/$tag.log 2>&1
      echo "$(date -Is) $tag exit $? $(grep "converged in" $RUN/logs/$tag.log)" >> $RUN/COMMITS; }
R="r2SCAN+metaVV10(9.0)"; X="SCH-SI+metaVV10(9.0)"
( r 0 D 1.0 "$R"; r 0 D 0.5 "$X" ) & ( r 1 D 0.5 "$R"; r 1 a 0.5 "$X" ) & ( r 2 a 0.5 "$R"; r 2 D 0.0 "$R" ) & ( r 3 D 1.0 "$X"; r 3 D 0.25 "$R" ) &
wait; echo "$(date -Is) end" >> $RUN/COMMITS
