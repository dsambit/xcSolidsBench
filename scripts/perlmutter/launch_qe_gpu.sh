#!/bin/bash
# One self-terminating allocation (one GPU of a shared node, 32 threads) for a script of this repository in the environment of env_qe_gpu.sh.
#   setsid nohup bash launch_qe_gpu.sh RUN XCSB_COMMIT MINUTES SCRIPT [ARGS...] > RUN/launcher.out 2>&1 < /dev/null &
# It first waits (at most WAIT_H hours, default 6) until no xcgpu_ job is queued or running: one GPU allocation of ours at a time.
set -u
W=/pscratch/sd/d/dsambit/xc_functional_dev
RUN=$1; XS=$2; MIN=$3; shift 3
mkdir -p $RUN/code
log() { echo "$(date -Is) $*" >> $RUN/launch.log; }
S=$RUN/code/xcSolidsBench
[ -d $S ] || { git clone -q --shared --no-checkout $W/xcSolidsBench.git $S && git -C $S checkout -q --detach $XS; } || { log "REFUSED: xcSolidsBench $XS"; exit 1; }
[ -f $S/$1 ] || { log "REFUSED: no $1 at $XS"; exit 1; }
END=$(( $(date +%s) + ${WAIT_H:-6} * 3600 ))
log "waiting for a free slot (launcher pid $$ on $(hostname))"
while Q=$(squeue --me -h -o %j) || Q=xcgpu_unknown; echo "$Q" | grep -q "^xcgpu_"; do
    [ $(date +%s) -gt $END ] && { log "STOP: no free slot"; exit 1; }
    sleep 300
done
OUT=$(salloc --no-shell -N 1 -C gpu --gpus 1 -q shared_interactive -t $MIN -A m2360_g -J xcgpu_qebuild 2>&1)
J=$(echo "$OUT" | grep -o 'Granted job allocation [0-9]*' | grep -o '[0-9]*$')
[ -n "$J" ] || { log "salloc failed: $(echo $OUT | tail -c 500)"; exit 1; }
trap 'scancel $J; log "job $J ended"' EXIT
log "job $J on $(squeue -j $J -h -o %N): $*"
SCRIPT=$1; shift
srun --jobid=$J --overlap -N1 -n1 -c 32 --gpus=1 --cpu-bind=none bash $S/$SCRIPT "$@" > $RUN/job.out 2>&1
log "exit $?"
