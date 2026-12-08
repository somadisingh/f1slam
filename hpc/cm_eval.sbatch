#!/bin/bash
# Pilot eval of one variant (src/pilot_eval.py): sbatch hpc/cm_eval.sbatch <variant>
#SBATCH --job-name=f1cme
#SBATCH -A cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=00:28:00
#SBATCH --output=/scratch/ss20288/f1/logs/cm_eval_%x_%j.out
cd /scratch/ss20288/f1/repo
../env/bin/python -u -I src/pilot_eval.py ../work/a1_megaloc ../work/pilot ../data ../splits/folds.csv "$1"
