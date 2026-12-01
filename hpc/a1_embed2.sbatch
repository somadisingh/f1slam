#!/bin/bash
#SBATCH --job-name=f1a1emb2
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/ss20288/f1/logs/a1emb2_%j.out
# A1 MegaLoc embeddings on a 2xA100 node: shards K and K+1 of N run side by side, one per GPU, 11 decode
# workers each. (The 1xA100 pool c12m85-a100-1 failed to power up nodes on 2026-12-01.)
#   env -u SLURM_GET_USER_ENV sbatch -A <account> --export=ALL,K=0,N=4 hpc/a1_embed2.sbatch
set -euo pipefail
R=/scratch/ss20288/f1
export HF_HOME=$R/.hf TORCH_HOME=$R/.torch HF_HUB_OFFLINE=1
cd $R
nvidia-smi --query-gpu=index,name --format=csv,noheader
pids=()
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g env/bin/python -u -I src/a1_embed.py $R/data ${OUT:-$R/work/a1_megaloc} $((K + g)) $N 11 \
    ${MAX_CLIPS:-} > $R/logs/a1emb2_${SLURM_JOB_ID}_shard$((K + g)).out 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
tail -2 $R/logs/a1emb2_${SLURM_JOB_ID}_shard*.out
exit $rc
