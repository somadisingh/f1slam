#!/bin/bash
#SBATCH --job-name=f1x_da
#SBATCH --array=0-7
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/pa2753/f1/work/depthyaw/logs/da_%A_%a.out
# PLAN 13.1: Depth Anything V2 Small far-pixel flow features. LIST (clip list) and OUTD (output dir) via env.
R=/scratch/pa2753/f1
cd $R
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 TPW=2 OMP_NUM_THREADS=2
env/bin/python -u -I repo/src/depth_yaw.py data ${OUTD:-work/depthyaw/pilot} ${LIST:-work/depthyaw/pilot_all.txt} \
  $SLURM_ARRAY_TASK_ID ${NSH:-8} 16
