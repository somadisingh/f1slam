#!/bin/bash
#SBATCH --job-name=f1a1emb
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/ss20288/f1/logs/a1emb_%j.out
# A1 MegaLoc embeddings, shard K of N. Submit one job per shard, rotating accounts:
#   env -u SLURM_GET_USER_ENV sbatch -A <account> --export=ALL,K=0,N=4 hpc/a1_embed.sbatch
# Resumes from saved parts if requeued. Weights pre-fetched into $TORCH_HOME / $HF_HOME on a CPU node.
set -euo pipefail
R=/scratch/ss20288/f1
export HF_HOME=$R/.hf TORCH_HOME=$R/.torch HF_HUB_OFFLINE=1
cd $R
nvidia-smi --query-gpu=name --format=csv,noheader
env/bin/python -u -I src/a1_embed.py $R/data ${OUT:-$R/work/a1_megaloc} $K $N 11 ${MAX_CLIPS:-}
