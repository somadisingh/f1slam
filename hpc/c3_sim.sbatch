#!/bin/bash
# PLAN 14.2 C3: joint per-clip distance scale in the drive stitcher (src/drive_match.py JSCALE), noisy sim A/B.
# Task = arm*2 + seed. Arms: 0 base, 1 JS_SB .03 WP .25, 2 SB .02, 3 SB .05, 4 SB .03 WP .5. Speeds: fold-OOF audio
# (LOCO files are on Torch only) + test-like noise lap 2 % / clip 3 %, LOO yaw lags (trackB_log 19).
#SBATCH --job-name=f1c3
#SBATCH -A cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH --time=00:28:00
#SBATCH --array=0-9
#SBATCH --output=/scratch/ss20288/f1/logs/c3_sim_%A_%a.out
R=/scratch/ss20288/f1
cd $R/repo
i=$SLURM_ARRAY_TASK_ID; arm=$((i / 2)); seed=$((i % 2))
SB=(0 0.03 0.02 0.05 0.03); WP=(0.25 0.25 0.25 0.25 0.5)
export OMP_NUM_THREADS=24 MODE=sim REFINE=1 R_SD=15 NOISE_LAP=0.02 NOISE_CLIP=0.03 NOISE_SEED=$seed
export YAW_LAGS="2025_bahrain=0.29:2025_british=0.19:2025_canadian=0.30:2025_hungarian=0.22:2025_japanese=0.07:2025_singapore=0.28"
if [ $arm -gt 0 ]; then export JSCALE=1 JS_SB=${SB[$arm]} JS_WP=${WP[$arm]}; fi
../env/bin/python -u -I src/drive_match.py $R/data $R/share/trackB_bundle_20261201 $R/work/c3/speed $R/work/c3/sim_a${arm}_s${seed}
