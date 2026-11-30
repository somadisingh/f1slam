#!/bin/bash
#SBATCH --job-name=f1ovl
#SBATCH --partition=n2c48m24
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ss20288/f1/logs/ovl_%j.out
# P0.3 / X1 matching; submit with --dependency=afterok:<frame_index array job>
set -euo pipefail
R=/scratch/ss20288/f1
cd $R
n=$(ls work/frame_index/shard_*.npz 2>/dev/null | wc -l)
if [ "$n" -ne 4 ]; then echo "ERROR: $n of 4 shards present"; exit 1; fi
env/bin/python -u -I src/overlap_match.py $R/work/frame_index $R/splits/train_groups.csv $R/splits/folds.csv $R/work/overlap
