#!/bin/bash
#SBATCH -J audio_speed
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -t 2:00:00
#SBATCH -o /scratch/pa2753/f1/logs/audio_speed_burst_%j.out
# Burst (OOD) backup for hpc/audio_speed.sbatch. Usage: sbatch hpc/audio_speed_burst.sbatch final|folds|loco
R=/scratch/pa2753/f1
cd $R/repo
/scratch/pa2753/envs/geo/bin/python -u -I src/audio_speed.py $R/data $R/work/audio splits/folds.csv $R/preds/audio_speed ${1:-final}
