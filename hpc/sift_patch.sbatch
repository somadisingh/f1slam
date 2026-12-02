#!/bin/bash
#SBATCH -J f1x_siftp
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 2:00:00
#SBATCH --array=0-7
#SBATCH -o /scratch/pa2753/f1/logs/siftp_%A_%a.out
# Patch run: SIFT ends whose search centre moved > 10 m between v4r and v5m pre-stack rows (list from sift_moved.csv).
cd /scratch/pa2753/f1
SIFT_PRIOR=v5m SIFT_ONLY=/scratch/pa2753/f1/work/sift_moved.csv /scratch/pa2753/f1/env/bin/python -u repo/src/sift_ends.py "$SLURM_ARRAY_TASK_ID" 8 16
