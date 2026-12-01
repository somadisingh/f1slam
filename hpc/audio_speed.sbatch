#!/bin/bash
#SBATCH -J audio_speed
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -t 2:00:00
#SBATCH --array=0-2
#SBATCH -o /scratch/pa2753/f1/logs/audio_speed_%A_%a.out
# Audio speed model (src/audio_speed.py): task 0 = folds OOF, 1 = leave-circuits-out, 2 = final (holdout + test).
# Submit: hpc/race_submit.sh gpu hpc/audio_speed.sbatch
R=/scratch/pa2753/f1
MODES=(folds loco final)
cd $R/repo
for i in $(seq 1 90); do [ "$(ls $R/work/audio/audio_*.npz 2>/dev/null | wc -l)" -ge 8 ] && break; sleep 20; done; sleep 60  # wait for extraction
$R/env/bin/python -u -I src/audio_speed.py $R/data $R/work/audio splits/folds.csv $R/preds/audio_speed ${MODES[$SLURM_ARRAY_TASK_ID]}
