#!/bin/bash
#SBATCH -J f1x_dmsim
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 01:30:00
#SBATCH -o /scratch/pa2753/f1/logs/dmsim_%j.out
# drive_match sim A/B for PLAN 12.3 / L3: $1 = tag, rest = VAR=value env settings on top of the noisy-sim base
# (NOISE_LAP 0.02, NOISE_CLIP 0.03, YAW_LAG 0.15, REFINE=1 R_SD=15). Out: work/vo/dm_<tag>; yaw.npz copied from preds/drive_lagc.
R=/scratch/pa2753/f1; TAG=$1; shift
O=$R/work/vo/dm_$TAG; mkdir -p $O; cp -n $R/preds/drive_lagc/yaw.npz $O/
cd $R/repo
env OMP_NUM_THREADS=16 MODE=sim NOISE_LAP=0.02 NOISE_CLIP=0.03 YAW_LAG=0.15 REFINE=1 R_SD=15 "$@" \
  $R/env/bin/python -u -I src/drive_match.py $R/data $R/bundle $R/preds/audio_speed $O
