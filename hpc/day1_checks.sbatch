#!/bin/bash
#SBATCH -J f1day1
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH -t 00:25:00
#SBATCH -o /scratch/ss20288/f1/logs/day1_%j.out
# Day-1 correctness checks (analysis/day1_checks.py), CPU only. Submit: env -u SLURM_GET_USER_ENV sbatch hpc/day1_checks.sbatch
R=/scratch/ss20288/f1
cd $R/repo
OMP_NUM_THREADS=24 $R/env/bin/python -u -I analysis/day1_checks.py $R/data $R/work/a1_mlpe/a1_frames.npz \
  $R/release_assets/test_speed.npz > $R/work/scan/day1_checks.txt 2>&1
echo "EXIT $?" >> $R/work/scan/day1_checks.txt
