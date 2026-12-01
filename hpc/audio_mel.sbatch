#!/bin/bash
#SBATCH -J audio_mel
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 0:45:00
#SBATCH --array=0-7
#SBATCH -o /scratch/pa2753/f1/logs/audio_%A_%a.out
# Log-mel audio features (src/audio_mel.py), 8 shards. Submit: hpc/race_submit.sh cpu hpc/audio_mel.sbatch
R=/scratch/pa2753/f1
cd $R/repo
$R/env/bin/python -u -I src/audio_mel.py $R/data $R/work/audio $SLURM_ARRAY_TASK_ID 8 $((SLURM_CPUS_PER_TASK - 1))
