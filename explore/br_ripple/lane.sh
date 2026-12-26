#!/bin/bash
# Runs a task list on the idle CPU cores of a running allocation, one task after another (login node, detached).
#   lane.sh JOBID NODE RANKS TASKFILE ROOT [DEADLINE_MIN]     task line: SYSTEM FUNCTIONAL ECUT NPOOL [broyden|simple]
set -u
J=$1; N=$2; R=$3; T=$4; ROOT=$5; END=$(( $(date +%s) + 60 * ${6:-30} ))
HERE=$(cd "$(dirname "$0")/../.." && pwd); source "$HERE/scripts/perlmutter/env_xcsb.sh"
export PYTHONPATH="$HERE/src" OMP_NUM_THREADS=1
mkdir -p "$ROOT/logs"
while read -r s f e p m; do
  m=${m:-broyden}; tag=${s}_${f}_${e}; [ $m = simple ] && tag=${tag}_simple
  [ -z "$s" ] && continue
  [ -f "$ROOT/$tag/profile.npz" ] && continue
  left=$(( (END - $(date +%s)) / 60 )); [ "$left" -lt 1 ] && { echo "deadline before $s $f $e"; break; }
  srun --jobid="$J" --overlap -w "$N" -N1 -n "$R" -c 1 --mem=90G --gpus=0 --cpu-bind=none -t "$left" \
    python "$HERE/explore/br_ripple/run.py" --system "$s" --functional "$f" --ecut "$e" --npool "$p" --mixer "$m" --root "$ROOT" \
    > "$ROOT/logs/$tag.out" 2>&1 < /dev/null
  echo "$(date +%T) $m rc $? $(grep -E "^$s " "$ROOT/logs/$tag.out" | tail -1)"
done < "$T"
echo "lane end $(date +%T)"
