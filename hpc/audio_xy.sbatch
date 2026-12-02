#!/bin/bash
#SBATCH -J f1x_audio_xy
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -t 2:00:00
#SBATCH -o /scratch/pa2753/f1/logs/f1x_audio_xy_%j.out
# Audio speed model trained on the smoothed xy displacement speed (TARGET=xy) instead of speed_mps.
# Usage: sbatch [--export=ALL,NSEED=1,XY_SM=25,OUT=...] hpc/audio_xy.sbatch final|folds
R=/scratch/pa2753/f1
cd $R/repo
export TARGET=xy
mkdir -p ${OUT:-$R/preds/audio_xy}
$R/env/bin/python -u -I src/audio_speed.py $R/data $R/work/audio splits/folds.csv ${OUT:-$R/preds/audio_xy} ${1:-final}
