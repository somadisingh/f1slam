#!/bin/bash
#SBATCH --job-name=s3dec
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_39_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/pa2753/f1/logs/s3dec_%j.out
# S3 (PLAN §11): kNN + trajectory decoder. MODE=oof (5-fold OOF score) or MODE=test (submission.csv).
# sbatch --export=ALL,MODE=oof hpc/s3_decode.sbatch
set -euo pipefail
R=/scratch/pa2753/f1
cd $R/repo
$R/env/bin/python -u -I src/s3_decode.py $R/work/s3_emb $R/data splits/folds.csv $R/preds/S3_knn ${MODE:-oof} 15
