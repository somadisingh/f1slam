#!/bin/bash
#SBATCH --job-name=f1stack
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/ss20288/f1/logs/stack_%j.out
# Finish the v4e->v4j rebuild on the new A1 (TAG): wait for the 180 frame_align tasks (unfinished ones: hpc/align_split_burst.sbatch),
# then end_stack + assemble (hpc/rebuild_v4e_v4j.sh). First copy to start takes the lock and cancels the others.
# CPU only (n2c48m24, 24 cpu / 23.5 GB nodes): end_stack peaks at 1.8 GB RSS (sacct, job 51828), nothing here needs a GPU.
# Never put these on the A100 partitions (they bill GPU minutes; if ever needed there, account cs_gy_6643-2026fa only).
#   for a in cs_gy_6643-2026fa cs_gy_6923-2026fa cs_gy_9223_int3-2026fa; do
#     env -u SLURM_GET_USER_ENV sbatch -A $a --export=ALL,TAG=mlpe hpc/stack_burst.sbatch; done
set -euo pipefail
R=/scratch/ss20288/f1
TAG=${TAG:-mlpe}
O=$R/rebuild/$TAG
# lock: first copy wins; a holder that is no longer in the queue (node reclaimed, not requeued) is taken over once
if mkdir $O/.stack_lock 2>/dev/null; then echo $SLURM_JOB_ID > $O/.stack_lock/job
else
  h=$(cat $O/.stack_lock/job 2>/dev/null || true)
  if [ "$h" != "$SLURM_JOB_ID" ]; then
    if [ -n "$h" ] && squeue -h -j "$h" 2>/dev/null | grep -q .; then echo "another copy ($h) holds the lock"; exit 0; fi
    mkdir $O/.stack_lock/takeover_$h 2>/dev/null || { echo "another copy took over from $h"; exit 0; }
    echo $SLURM_JOB_ID > $O/.stack_lock/job; echo "took over the lock from dead job $h"
  fi
fi
for j in $(squeue -u $USER -h -n f1stack -o %i); do [ "$j" != "$SLURM_JOB_ID" ] && scancel $j || true; done
export ROOT=$R REPO=$R/repo DATA=$R/data PY=$R/env/bin/python ASSETS=$R/release_assets THUMBS=$R/work/thumbs_u8 \
       OUT=$O ALIGN_ROOT=$O/align \
       SPEED_FOLDS=$R/release_assets/speed_folds.npz SPEED_TEST=$R/release_assets/test_speed.npz \
       A1_OOF=$R/rebuild/inputs_$TAG/a1_oof.csv A1_HO=$R/rebuild/inputs_$TAG/a1_holdout.parquet \
       A1_TEST=$R/rebuild/inputs_$TAG/a1_test.csv
L=$O/align/.locks   # unfinished align tasks are rerun in parts by hpc/align_split_burst.sbatch
until [ "$(ls $L/*/done 2>/dev/null | wc -l)" = 180 ]; do echo "waiting for alignment ($(ls $L/*/done 2>/dev/null | wc -l)/180)"; sleep 60; done
STEPS="end_stack assemble" bash $R/repo/hpc/rebuild_v4e_v4j.sh
md5sum $O/sub_v4j_rebuilt.csv
