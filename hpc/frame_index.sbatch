#!/bin/bash
#SBATCH --job-name=f1idx
#SBATCH --partition=n2c48m24
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/ss20288/f1/logs/idx_%A_%a.out
# P0.3: per-frame dhash + scenery thumbs for all 25,680 clips, 4 shards in parallel.
set -euo pipefail
R=/scratch/ss20288/f1
cd $R
env/bin/python -u -I src/frame_index.py $R/data $R/work/frame_index $SLURM_ARRAY_TASK_ID 4 22
