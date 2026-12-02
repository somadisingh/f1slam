#!/bin/bash
#SBATCH -J f1b_ustress_an
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o /scratch/pa2753/f1/logs/f1b_ustress_an_%j.out
# analysis/unseen_stress.py: $1 = spec json, $2 = tag (outputs work/unseen_stress/res_<tag>.csv, log in slurm out),
# optional $3 = test rows csv, $4 = output csv for the test unseen rows (S1 stacker).
R=/scratch/pa2753/f1; W=$R/work/unseen_stress
cd $R/repo_b
env OMP_NUM_THREADS=16 OUT_JSON=$W/res_$2.csv $R/env/bin/python -u -I analysis/unseen_stress.py $R/data $R/preds/audio_speed_ho $1 ${3:-} ${4:-} 2>&1 | grep -v -i warn
