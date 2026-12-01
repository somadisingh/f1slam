#!/bin/bash
#SBATCH -J drive_match
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 01:30:00
#SBATCH -o /scratch/pa2753/f1/logs/drive_match_%j.out
# Whole-drive map matching for unseen circuits (src/drive_match.py). MODE=sim|test|both. Submit: hpc/race_submit.sh cpu hpc/drive_match.sbatch
R=/scratch/pa2753/f1
cd $R/repo
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MODE=${MODE:-sim}
$R/env/bin/python -u -I src/drive_match.py $R/data $R/bundle ${SPEED:-$R/preds/audio_speed} ${OUT:-$R/preds/drive}
