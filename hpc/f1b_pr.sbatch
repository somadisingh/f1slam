#!/bin/bash
#SBATCH -J f1b_pr_run
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o /scratch/pa2753/f1/logs/f1b_pr_%j.out
# Pseudo-label kNN refinement on top of drive matching (src/drive_refine.py). env: VARIANTS, SIM_ONLY, GATE, SD (speed dir)
R=/scratch/pa2753/f1
cd $R/repo
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK WORKERS=$SLURM_CPUS_PER_TASK
$R/env/bin/python -u -I src/drive_refine.py $R/data $R/bundle ${SD:-$R/preds/audio_speed_ho} ${OUT:-$R/preds/drive_pr}
