#!/bin/bash
#SBATCH -J f1b_align
#SBATCH -c 16
#SBATCH --mem=40G
#SBATCH -t 3:00:00
#SBATCH --array=0-59
#SBATCH -o /scratch/pa2753/f1/logs/f1b_align_%A_%a.out
# Fine frame alignment (src/frame_align.py): 20 seen circuits x 3 chunks.
R=/scratch/pa2753/f1
cd $R/repo
SEEN=(2025_abu_dhabi 2025_australian 2025_austrian 2025_azerbaijan 2025_bahrain 2025_belgian 2025_british 2025_canadian
      2025_chinese 2025_emilia-romagna 2025_hungarian 2025_italian 2025_japanese 2025_las_vegas 2025_mexico_city 2025_monaco
      2025_qatar 2025_singapore 2025_spanish 2025_united_states)
T=${SEEN[$((SLURM_ARRAY_TASK_ID / 3))]}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
$R/env/bin/python -u -I src/frame_align.py $R/data $R/work/thumbs_u8 ${OUT:-$R/preds/align} $T $((SLURM_ARRAY_TASK_ID % 3)) 3
