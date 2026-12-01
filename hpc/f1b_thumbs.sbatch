#!/bin/bash
#SBATCH -J f1b_thumbs
#SBATCH -c 16
#SBATCH --mem=24G
#SBATCH -t 1:30:00
#SBATCH --array=0-15
#SBATCH -o /scratch/pa2753/f1/logs/f1b_thumbs_%A_%a.out
# Scenery-band thumbnails for all train + test clips (src/thumbs.py), 16 shards.
R=/scratch/pa2753/f1
cd $R/repo
$R/env/bin/python -u -I src/thumbs.py $R/data $R/work/thumbs_u8 $SLURM_ARRAY_TASK_ID 16 $SLURM_CPUS_PER_TASK
