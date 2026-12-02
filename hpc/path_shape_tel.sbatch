#!/bin/bash
#SBATCH -J f1shape
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH -t 00:25:00
#SBATCH -o /scratch/ss20288/f1/logs/shape_%j.out
# Path shape from other laps' telemetry, true and predicted fractions (analysis/path_shape_tel.py). CPU only.
# Submit: env -u SLURM_GET_USER_ENV sbatch hpc/path_shape_tel.sbatch
R=/scratch/ss20288/f1
mkdir -p $R/work/shape
cd $R/repo
OMP_NUM_THREADS=1 THREADS=20 $R/env/bin/python -u -I analysis/path_shape_tel.py $R/data $R/rebuild/timing_dt0/oof_diag.csv \
  $R/work/shape/shape_tel.csv
