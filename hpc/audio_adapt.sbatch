#!/bin/bash
#SBATCH -J f1a_adapt
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH -t 2:00:00
#SBATCH -o /scratch/pa2753/f1/logs/f1a_adapt_%j.out
# Audio test-lap adaptation (src/audio_adapt.py). MODE=val|final, LAB=labels csv, OUT.
R=/scratch/pa2753/f1
cd $R
OUT=${OUT:-$R/preds/audio_adapt}
env/bin/python -u -I repo/src/audio_adapt.py data work/audio repo/splits/folds.csv preds/audio_speed \
  ${LAB:-$R/work/audio_adapt/labels.csv} $OUT ${MODE:-val}
