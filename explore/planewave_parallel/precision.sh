#!/bin/bash
# The profile of a step and precision.py, side by side on the GPUs of a node (environment of scripts/perlmutter/launch_planewave.sh: RUN, S, C).
set -u
W=/pscratch/sd/d/dsambit/xc_functional_dev
source $W/env.sh
export PYTHONPATH=$S/src:$C/src XCHOLE_REFDATA=$C/refdata XCHOLE_NATIVE_BUILD=$RUN/native PYTHONDONTWRITEBYTECODE=1 XCSB_PSEUDO_DIR=$W/pseudo/sg15-1.2
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=8
PY=$W/envs/xcdev-gpu/bin/python; mkdir -p $RUN/logs
$PY -c "import xchole.native as n; print(n.build(gpu=True)); print(n.build(gpu=False))" > $RUN/logs/build.log 2>&1
go() { CUDA_VISIBLE_DEVICES=$1 timeout 900 $PY $S/explore/$3 --gpu "${@:4}" > $RUN/logs/$2.log 2>&1; echo "$(date -Is) $2 exit $?" >> $RUN/COMMITS; }
go 0 precision_al planewave_parallel/precision.py "Al111x5 SCH-SI 100" "Al111x5 r2SCAN 100" &
( go 1 profile_al planewave_profile/run.py --system Al111x5 --ecut 100; go 1 profile_al_r2scan planewave_profile/run.py --system Al111x5 --ecut 100 --functional r2SCAN
  go 1 profile_al_vv10 planewave_profile/run.py --system Al111x5 --ecut 100 --functional "SCH-SI+metaVV10(9.0)" ) &
( go 2 profile_xe planewave_profile/run.py --system Xe-Cu111 --ecut 60 --kmesh 2 2 1; go 2 profile_xe_r2scan planewave_profile/run.py --system Xe-Cu111 --ecut 60 --kmesh 2 2 1 --functional r2SCAN ) &
go 3 precision_ni planewave_parallel/precision.py "Ni SCH-SI 80 k=6x6x6" "Ni r2SCAN 80 k=6x6x6" &
wait
