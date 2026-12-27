#!/bin/bash
# One self-terminating interactive GPU allocation for job_planewave.sh (login node, detached):
#   setsid nohup bash launch_planewave.sh RUN XCSB_COMMIT XCHOLE_COMMIT TASKFILE [MINUTES=30] [gpu1|gpu] > RUN/launcher.out 2>&1 < /dev/null &
# gpu1: one GPU of a shared node; gpu: a node with four. QETASKS="SYSTEM:FUNCTIONAL:ECUT:NPOOL ...": the same cases with Quantum ESPRESSO (our CPU build
# through QEpy, explore/br_ripple/run.py) on 12 of the allocation's cores, side by side with the solver, for the comparison of the two codes;
# what is unfinished when the solver's list is done ends with the allocation.
# Code from the bare repositories only; the allocation is cancelled at the end in every case.
set -u
W=/pscratch/sd/d/dsambit/xc_functional_dev
source $W/env.sh
RUN=$1; XS=$2; XC=$3; TASKS=$4; MIN=${5:-30}; NODE=${6:-gpu1}
mkdir -p $RUN/code $RUN/qe
log() { echo "$(date -Is) $*" >> $RUN/launch.log; }
S=$RUN/code/xcSolidsBench; C=$W/xcHoleModelMeta-v3-trainval-${XC:0:9}
git clone -q --shared --no-checkout $W/xcSolidsBench.git $S && git -C $S checkout -q --detach $XS || { log "REFUSED: xcSolidsBench $XS"; exit 1; }
[ "$(git -C $C rev-parse HEAD)" = "$(git -C $W/xcHoleModelMeta.git rev-parse $XC)" ] && [ -e $C/refdata ] || { log "REFUSED: no clone $C at $XC (launch_interactive.sh CLONE_ONLY=1)"; exit 1; }
case $NODE in gpu1) A="-C gpu --gpus 1 -q shared_interactive" CPUS=32 G=1;; gpu) A="-C gpu --gpus-per-node 4 -q interactive" CPUS=128 G=4;; *) log "REFUSED: $NODE"; exit 1;; esac
OUT=$(salloc --no-shell -N 1 $A -t $MIN -A m2360_g -J xcgpu_planewave 2>&1)
J=$(echo "$OUT" | grep -o 'Granted job allocation [0-9]*' | grep -o '[0-9]*$')
[ -n "$J" ] || { log "salloc failed: $(echo $OUT | tail -c 500)"; exit 1; }
trap 'scancel $J; log "job $J ended"' EXIT
log "job $J on $(squeue -j $J -h -o %N)"
export RUN S C TASKS
srun --jobid=$J --overlap -N1 -n1 -c $CPUS --gpus=$G --cpu-bind=none bash $S/scripts/perlmutter/job_planewave.sh > $RUN/job.out 2>&1 &
MAIN=$!
( source $S/scripts/perlmutter/env_xcsb.sh; export PYTHONPATH=$S/src OMP_NUM_THREADS=1
  for q in ${QETASKS:-}; do
      IFS=: read -r s f e p <<< "$q"
      srun --jobid=$J --overlap -N1 -n 12 -c 2 --gpus=0 --cpu-bind=none python $S/explore/br_ripple/run.py --system $s --functional $f --ecut $e \
          --npool $p --root $RUN/qe > $RUN/qe/${s}_${f}_$e.out 2>&1 < /dev/null
      log "QE (CPU) $s $f $e exit $?: $(grep "^$s " $RUN/qe/${s}_${f}_$e.out | tail -1)"
  done ) &
wait $MAIN
log "job script exit $?"
