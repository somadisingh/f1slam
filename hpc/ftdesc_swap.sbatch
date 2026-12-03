#!/bin/bash
#SBATCH -J f1x_ftswap
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/pa2753/f1/work/ftdesc/logs/swap_%j.out
# Swap test for the fine-tuned descriptor: v5m-base rows, path points moved toward the ftdesc estimate at w = 1/0.5/0.25.
# Usage: race_submit.sh cpu hpc/ftdesc_swap.sbatch <tag> [ho|oof] [rows.csv] [col: fd|top1_]
R=/scratch/pa2753/f1
cd $R
TAG=$1; K=${2:-ho}; COL=${4:-fd}
ROWS=${3:-$R/work/addons/base/${K}.csv}
O=$R/work/ftdesc/$TAG/swap_$K; mkdir -p $O
PY=$R/env/bin/python
$PY -c "
import pandas as pd, numpy as np
d = pd.read_csv('$R/work/ftdesc/$TAG/loc_$K.csv')
for k in range(6):
    v = d['${COL}%d' % k]; d['fd%d' % k] = v.where(v.notna(), d['fv%d' % k])
d.to_csv('$O/donor.csv', index=False)"
for w in 1.0 0.5 0.25; do
  $PY -u -I repo/analysis/trackb_probes/donor_blend.py $ROWS $O/donor.csv $O/rows_w$w.csv $w
done
$PY -u -I repo_b/analysis/addon_eval.py data $K $O/eval base=$ROWS w1=$O/rows_w1.0.csv w05=$O/rows_w0.5.csv w025=$O/rows_w0.25.csv
