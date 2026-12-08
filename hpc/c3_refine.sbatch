#!/bin/bash
# PLAN 14.2 C3 through pseudo-label refinement (src/drive_refine.py, aud12_fit, 2 rounds), sim only.
# Tasks 0-5: arm (0 base, 1 JS_SB .02, 2 JS_SB .03) x noise seed (0, 1), noise lap 2 % / clip 3 %;
# tasks 6-7: clean audio, base / JS_SB .02.
#SBATCH --job-name=f1c3r
#SBATCH -A cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH --time=00:28:00
#SBATCH --array=0-7
#SBATCH --output=/scratch/ss20288/f1/logs/c3_ref_%A_%a.out
R=/scratch/ss20288/f1
cd $R/repo
i=$SLURM_ARRAY_TASK_ID
SB=(0 0.02 0.03 0 0.02 0.03 0 0.02); SEED=(0 0 0 1 1 1 0 0)
export OMP_NUM_THREADS=24 WORKERS=24 VARIANTS=aud12_fit SIM_ONLY=1 NO_BASE_CHECK=1 REF_DIR=$R/work/c3/sim_a0_s0 NOISE_SEED=${SEED[$i]}
if [ $i -lt 6 ]; then export NOISE_LAP=0.02 NOISE_CLIP=0.03; fi
export YAW_LAGS="2025_bahrain=0.29:2025_british=0.19:2025_canadian=0.30:2025_hungarian=0.22:2025_japanese=0.07:2025_singapore=0.28"
if [ "${SB[$i]}" != "0" ]; then export JSCALE=1 JS_SB=${SB[$i]}; fi
O=$R/work/c3/ref_t$i
mkdir -p $O; ln -sf $R/work/c3/sim_a0_s0/yaw.npz $O/yaw.npz
../env/bin/python -u -I src/drive_refine.py $R/data $R/share/trackB_bundle_20261201 $R/work/c3/speed $O
