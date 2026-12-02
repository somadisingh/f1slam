#!/bin/bash
#SBATCH -J f1x_sift
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 6:00:00
#SBATCH --array=0-63
#SBATCH -o /scratch/pa2753/f1/logs/sift_%A_%a.out
cd /scratch/pa2753/f1
/scratch/pa2753/f1/env/bin/python -u repo/src/sift_ends.py "$SLURM_ARRAY_TASK_ID" 64 16
