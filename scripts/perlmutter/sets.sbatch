#!/bin/bash
#SBATCH -C gpu&hbm80g --gpus-per-node=4 -q debug -t 00:30:00
# Lines of arguments for `python -m xcsb`, one process per GPU: every process goes through all lines of the file, and each case is taken by one of them. The records that a job
# has no time for are made by the next one with the same file.
#   cd RUN; sbatch -N 2 -A ACCOUNT -J NAME --export=ALL,S=...,N=...,C=...,W=... $S/scripts/perlmutter/sets.sbatch LINES
# S, N, C: checkouts of this repository, nonlocalXCPW and xcHoleModelMeta; W: the project's folder (env.sh, pseudo, envs). A line: set LC20 --functional PBE --out LC20 --gpu
source /etc/profile; source $W/env.sh; unset CUDA_VISIBLE_DEVICES
RUN=$PWD; mkdir -p logs native
export PYTHONPATH=$S/src:$N/src:$C/src:$W/envs/mpi4py_craympich XCSB_PSEUDO_DIR=$W/pseudo XCHOLE_REFDATA=$C/refdata XCHOLE_NATIVE_BUILD=$RUN/native CUPY_CACHE_DIR=$RUN/cupy
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MPICH_GPU_SUPPORT_ENABLED=0 PY=$W/envs/xcgpu-jax0122/bin/python LINES_=$1
echo "$(date -Is) job $SLURM_JOB_ID $1 xcsb $(git -C $S rev-parse HEAD) nonlocalxcpw $(git -C $N rev-parse HEAD) xchole $(git -C $C rev-parse HEAD) on $SLURM_JOB_NODELIST" >> COMMITS
srun --ntasks-per-node=4 -c 16 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
    export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID; sleep $((SLURM_PROCID % 4))
    while read -r line; do [ -n "$line" ] && $PY -m xcsb $line; done < $LINES_ > logs/$SLURM_JOB_ID.$SLURM_PROCID.log 2>&1'
echo "$(date -Is) job $SLURM_JOB_ID end" >> COMMITS
