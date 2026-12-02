#!/bin/bash
#SBATCH -J f1x_sgate
#SBATCH -c 16
#SBATCH --mem 64G
#SBATCH -t 3:00:00
#SBATCH -o /scratch/pa2753/f1/logs/sgate_%x_%j.out
# A/B of the end stacker with / without SIFT end features ($1 = off | on), on the v5m pre-stack rows (output/a1_mlpe).
# Same settings as rebuild_v4e_v4j.sh step_end_stack. Alignment features: the Torch align_seg{2,1,4}full runs.
set -euo pipefail
R=/scratch/pa2753/f1; P=$R/preds
ALIGN=$P/align_seg2full:$P/align_seg1full:$P/align_seg4full
SIFTV=""; [ "${1:-off}" = on ] && SIFTV=$R/work/sift_ends:$R/work/sift_ends_v5m
cd $R/repo
env -u NOISE_TR -u NOISE -u ALIGN_KS -u RATE SIFT="$SIFTV" \
  OMP_NUM_THREADS=16 ITER=600 LR=0.03 LEAF=63 AUD=0 FIT=1 PATH_STACK=1 BEST_A=1.0 ALIGN="$ALIGN" A=1.0 \
  $R/env/bin/python -u -I analysis/end_stack.py $R/data $P/a1_mlpe/v5m_oof_rows_v4e.csv $P/audio_speed/speed_folds.npz \
  $P/a1_mlpe/v5m_ho_rows_v4e.csv $P/audio_speed/test_speed.npz $P/a1_mlpe/v5m_sub_v4e_pathaudio_ends.csv \
  $R/work/sgate_${1:-off}.csv
