#!/bin/bash
#SBATCH --job-name=f1pilot
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ss20288/f1/logs/pilot_embed_%j.out
# Backbone pilot (DINOv3-L, PE-core-L) on the pilot-track clips; the list is split in two halves, one per GPU.
# Submitted once per account (cs_gy_6643, cs_gy_6923, cs_gy_9223_int3) for the best chance of a node; the first copy
# to start takes the lock and cancels the others.
#   for a in cs_gy_6643-2026fa cs_gy_6923-2026fa cs_gy_9223_int3-2026fa; do
#     env -u SLURM_GET_USER_ENV sbatch -A $a hpc/pilot_embed.sbatch; done
set -euo pipefail
R=/scratch/ss20288/f1
if ! mkdir $R/work/pilot/.run_lock 2>/dev/null; then echo "another copy holds the lock"; exit 0; fi
for j in $(squeue -u $USER -h -n f1pilot -o %i); do [ "$j" != "$SLURM_JOB_ID" ] && scancel $j || true; done
export HF_HOME=$R/.hf TORCH_HOME=$R/.torch HF_HUB_OFFLINE=1
cd $R
nvidia-smi --query-gpu=index,name --format=csv,noheader
# also runs on a 1xA100 node (sbatch -p c12m85-a100-1 --gres=gpu:1 --cpus-per-task=12 --mem=80G): both halves share GPU 0
NG=$(nvidia-smi -L | wc -l); NW=$(( SLURM_CPUS_PER_TASK / 2 - 1 ))
pids=()
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$(( g % NG )) env/bin/python -u -I src/pilot_embed.py $R/data $R/work/pilot/clips_$g.txt \
    $R/work/pilot/emb_$g $NW > $R/logs/pilot_embed_${SLURM_JOB_ID}_$g.out 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
tail -n 3 $R/logs/pilot_embed_${SLURM_JOB_ID}_*.out
exit $rc
