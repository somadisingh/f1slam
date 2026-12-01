#!/bin/bash
#SBATCH -J f1a_adapt
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -t 2:00:00
#SBATCH -o /scratch/pa2753/f1/logs/f1a_adapt_burst_%j.out
# Burst (OOD) backup for hpc/audio_adapt.sbatch. Usage: sbatch hpc/audio_adapt_burst.sbatch val|final
R=/scratch/pa2753/f1
cd $R/repo
/scratch/pa2753/envs/geo/bin/python -u -I src/audio_adapt.py $R/data $R/work/audio splits/folds.csv $R/preds/audio_speed \
  $R/work/audio_adapt/labels.csv $R/preds/audio_adapt ${1:-final}
