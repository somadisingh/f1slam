#!/bin/bash
#SBATCH -J f1n_anchor
#SBATCH -c 32
#SBATCH --mem=160G
#SBATCH -t 2:00:00
#SBATCH -o /scratch/pa2753/f1/logs/f1n_anchor_%j.out
# Partial train-footage anchors for seen test rows (src/anchor_seen.py). MODE=val|test
R=/scratch/pa2753/f1
cd $R/repo
MODE=${MODE:-val}
if [ "$MODE" = val ]; then BASE=$R/bundle/a1_oof_predictions_v2.csv; SPD=$R/preds/audio_speed/speed_folds.npz
else BASE=${BASE:-$R/preds/sub/sub_v4k_ftlag_stack.csv}; SPD=$R/preds/audio_adapt/test_speed.npz; fi
OVERLAP=$R/preds/end_stack/overlap_detect.csv $R/env/bin/python -u -I src/anchor_seen.py $R/data $R/work/thumbs_u8 \
  $BASE $SPD ${OUT:-$R/preds/anchor} $MODE
