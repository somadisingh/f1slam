#!/bin/bash
#SBATCH --job-name=f1thumb
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=16
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --array=0-15
#SBATCH --output=/scratch/ss20288/f1/logs/thumbs_%A_%a.out
# Scenery-band thumbnails (src/thumbs.py) on burst, 16 shards, for src/frame_align.py. Submitted once per account;
# each shard is run by the first task to take its lock (mkdir), the other copies exit.
#   for a in cs_gy_6643-2026fa cs_gy_6923-2026fa cs_gy_9223_int3-2026fa; do
#     env -u SLURM_GET_USER_ENV sbatch -A $a hpc/thumbs_burst.sbatch; done
set -euo pipefail
R=/scratch/ss20288/f1
k=$SLURM_ARRAY_TASK_ID
mkdir -p $R/work/thumbs_u8
if ! mkdir $R/work/thumbs_u8/.lock_$k 2>/dev/null; then echo "shard $k taken"; exit 0; fi
cd $R
env/bin/python -u -I src/thumbs.py $R/data $R/work/thumbs_u8 $k 16 $SLURM_CPUS_PER_TASK
