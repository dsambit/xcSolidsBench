#!/bin/bash
# One self-terminating interactive GPU allocation for job_planewave.sh, or another script of the repository, JOB (login node, detached):
#   setsid nohup bash launch_planewave.sh RUN XCSB_COMMIT SOLVER_COMMIT XCHOLE_COMMIT TASKFILE [MINUTES=30] [gpu1|gpu] > RUN/launcher.out 2>&1 < /dev/null &
# TASKFILE: one case per line (src/xcsb/bench/cases.py). gpu1: one GPU of a shared node; gpu: a node with four, which share the list.
# Code from the bare repositories only; the allocation is cancelled at the end in every case.
set -u
W=/pscratch/sd/d/dsambit/xc_functional_dev
source $W/env.sh
RUN=$1; XS=$2; XN=$3; XC=$4; TASKS=$5; MIN=${6:-30}; NODE=${7:-gpu1}
mkdir -p $RUN/code
log() { echo "$(date -Is) $*" >> $RUN/launch.log; }
S=$RUN/code/xcSolidsBench; N=$RUN/code/nonlocalXCPW; C=$W/xcHoleModelMeta-v3-trainval-${XC:0:9}
git clone -q --shared --no-checkout $W/xcSolidsBench.git $S && git -C $S checkout -q --detach $XS || { log "REFUSED: xcSolidsBench $XS"; exit 1; }
git clone -q --shared --no-checkout $W/nonlocalXCPW.git $N && git -C $N checkout -q --detach $XN || { log "REFUSED: nonlocalXCPW $XN"; exit 1; }
[ "$(git -C $C rev-parse HEAD)" = "$(git -C $W/xcHoleModelMeta.git rev-parse $XC)" ] && [ -e $C/refdata ] || { log "REFUSED: no clone $C at $XC (launch_interactive.sh CLONE_ONLY=1)"; exit 1; }
case $NODE in gpu1) A="-C gpu --gpus 1 -q shared_interactive" CPUS=32 G=1;; gpu) A="-C gpu --gpus-per-node 4 -q interactive" CPUS=128 G=4;; *) log "REFUSED: $NODE"; exit 1;; esac
OUT=$(salloc --no-shell -N 1 $A -t $MIN -A m2360_g -J xcgpu_planewave 2>&1)
J=$(echo "$OUT" | grep -o 'Granted job allocation [0-9]*' | grep -o '[0-9]*$')
[ -n "$J" ] || { log "salloc failed: $(echo $OUT | tail -c 500)"; exit 1; }
mkdir -p $W/.clone_users/$(basename $C); U=$W/.clone_users/$(basename $C)/$(hostname -s).$$.$(date +%s); echo $RUN > $U          # another job's clean-up keeps the clone
trap 'scancel $J; rm -f $U; log "job $J ended"' EXIT
log "job $J on $(squeue -j $J -h -o %N)"
export RUN S N C TASKS
srun --jobid=$J --overlap -N1 -n1 -c $CPUS --gpus=$G --cpu-bind=none bash $S/${JOB:-scripts/perlmutter/job_planewave.sh} > $RUN/job.out 2>&1
log "job script exit $?"
