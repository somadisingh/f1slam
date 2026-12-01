#!/bin/bash
#SBATCH --job-name=s3emb
#SBATCH --partition=l40s_public,h200_public
#SBATCH --account=torch_pr_39_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-7
#SBATCH --output=/scratch/pa2753/f1/logs/s3emb_%A_%a.out
# S3 (PLAN §11): DINOv2-B descriptors of the scenery band at 2 fps, shard $SLURM_ARRAY_TASK_ID of $SLURM_ARRAY_TASK_COUNT.
set -euo pipefail
R=/scratch/pa2753/f1
export XDG_CACHE_HOME=$R/.cache HF_HOME=$R/.cache/hf
cd $R/repo
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$R/env/bin/python -u -I src/s3_embed.py $R/data ${OUT:-$R/work/s3_emb} $SLURM_ARRAY_TASK_ID $SLURM_ARRAY_TASK_COUNT $((SLURM_CPUS_PER_TASK - 1)) 25 0.46
