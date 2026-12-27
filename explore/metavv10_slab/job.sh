#!/bin/bash
# The variants of variants.py on the four GPUs of a node (environment of scripts/perlmutter/job_planewave.sh: RUN, S, C).
set -u
W=/pscratch/sd/d/dsambit/xc_functional_dev
source $W/env.sh
export PYTHONPATH=$S/src:$C/src XCHOLE_REFDATA=$C/refdata XCHOLE_NATIVE_BUILD=$RUN/native PYTHONDONTWRITEBYTECODE=1 XCSB_PSEUDO_DIR=$W/pseudo/sg15-1.2
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8
PY=$W/envs/xcdev-gpu/bin/python; mkdir -p $RUN/logs
$PY -c "import xchole.native as n; print(n.build(gpu=True)); print(n.build(gpu=False))" > $RUN/logs/build.log 2>&1
r() { local g=$1 kind=$2 f=$3; local tag=${f%%+*}_${kind}_$(echo $f | tr -dc 0-9. | tail -c 4 | tr -d .)
      echo "Al111x5 $f 100" > $RUN/list_$tag
      CUDA_VISIBLE_DEVICES=$g timeout 300 $PY $S/explore/metavv10_slab/variants.py $kind $RUN/list_$tag $RUN/$tag gpu > $RUN/logs/$tag.log 2>&1
      echo "$(date -Is) $tag exit $? $(grep "converged in" $RUN/logs/$tag.log)" >> $RUN/COMMITS; }
( r 0 std "r2SCAN+metaVV10(9.0)"; r 0 std "r2SCAN+metaVV10(5.9)" ) & ( r 1 masked "r2SCAN+metaVV10(9.0)"; r 1 meta "r2SCAN+metaVV10(5.9)" ) &
( r 2 std "SCH-SI+metaVV10(9.0)" ) & ( r 3 masked "SCH-SI+metaVV10(9.0)" ) &
wait; echo "$(date -Is) end" >> $RUN/COMMITS
