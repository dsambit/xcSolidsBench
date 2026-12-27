#!/bin/bash
# transport.py on the four GPUs of a node with both ways to give a rank its GPU (environment of scripts/perlmutter/launch_planewave.sh: RUN, S).
set -u
W=/pscratch/sd/d/dsambit/xc_functional_dev
source $W/env.sh
export PYTHONPATH=$W/envs/mpi4py_craympich PYTHONDONTWRITEBYTECODE=1 MPICH_GPU_SUPPORT_ENABLED=1 OMP_NUM_THREADS=8
PY=$W/envs/xcdev-gpu/bin/python; mkdir -p $RUN/logs
nvidia-smi topo -m > $RUN/logs/topology.txt
module list > $RUN/logs/modules.txt 2>&1
T=$S/explore/planewave_parallel/transport.py
go() { local name=$1; shift; timeout 240 srun --overlap -N1 -n4 -c 8 --gpus-per-node=4 --cpu-bind=none bash -c "$1" > $RUN/logs/$name.log 2>&1; echo "$(date -Is) $name exit $?" >> $RUN/COMMITS; }
go bound "CUDA_VISIBLE_DEVICES=\$SLURM_LOCALID exec $PY $T bound mpi nccl"
go visible "exec $PY $T visible mpi nccl"
go bound_no_ipc "MPICH_GPU_IPC_ENABLED=0 CUDA_VISIBLE_DEVICES=\$SLURM_LOCALID exec $PY $T bound mpi"
