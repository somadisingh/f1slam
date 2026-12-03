#!/bin/bash
#SBATCH -J f1x_ftfr
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 3:00:00
#SBATCH --array=0-23
#SBATCH -o /scratch/pa2753/f1/logs/ftfr_%A_%a.out
# Scenery-band JPEG crops (src/ftdesc_frames.py) for train clips, 24 shards. SPLIT=test for the test clips.
R=/scratch/pa2753/f1
cd $R/repo
$R/env/bin/python -u -I src/ftdesc_frames.py $R/data $R/work/ftdesc/frames ${SPLIT:-train} $SLURM_ARRAY_TASK_ID 24 $SLURM_CPUS_PER_TASK
