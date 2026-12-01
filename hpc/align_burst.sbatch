#!/bin/bash
#SBATCH --job-name=f1align
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=16
#SBATCH --mem=20G
#SBATCH --time=03:00:00
#SBATCH --array=0-179
#SBATCH --output=/scratch/ss20288/f1/logs/align_%A_%a.out
# Frame alignment for the v4e->v4j rebuild on the new A1 (hpc/rebuild_v4e_v4j.sh STEPS=align_task) on burst.
# Array index i: SEG = (2 1 4)[i / 60], task = i % 60 (track = task / 3, chunk = task % 3). Submitted once per account
# (and on several partitions); each (SEG, task) is run by the first copy to take its lock, the others exit.
#   for a in cs_gy_6643-2026fa cs_gy_6923-2026fa cs_gy_9223_int3-2026fa; do
#     env -u SLURM_GET_USER_ENV sbatch -A $a --export=ALL,TAG=mlpe hpc/align_burst.sbatch; done
set -euo pipefail
R=/scratch/ss20288/f1
TAG=${TAG:-mlpe}
SEGS=(2 1 4)
i=$SLURM_ARRAY_TASK_ID
export SEG=${SEGS[$((i / 60))]} TASK=$((i % 60))
L=$R/rebuild/$TAG/align/.locks
mkdir -p $L
if ! mkdir $L/seg${SEG}_$TASK 2>/dev/null; then echo "seg $SEG task $TASK taken"; exit 0; fi
export ROOT=$R REPO=$R/repo DATA=$R/data PY=$R/env/bin/python ASSETS=$R/release_assets THUMBS=$R/work/thumbs_u8 \
       OUT=$R/rebuild/$TAG ALIGN_ROOT=$R/rebuild/$TAG/align STEPS=align_task \
       SPEED_FOLDS=$R/release_assets/speed_folds.npz SPEED_TEST=$R/release_assets/test_speed.npz \
       A1_OOF=$R/rebuild/inputs_$TAG/a1_oof.csv A1_HO=$R/rebuild/inputs_$TAG/a1_holdout.parquet \
       A1_TEST=$R/rebuild/inputs_$TAG/a1_test.csv
if ! bash $R/repo/hpc/rebuild_v4e_v4j.sh; then rmdir $L/seg${SEG}_$TASK; exit 1; fi
touch $L/seg${SEG}_$TASK/done
