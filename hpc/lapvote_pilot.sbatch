#!/bin/bash
#SBATCH -J f1lapvote
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH -t 00:45:00
#SBATCH --array=0-3
#SBATCH -o /scratch/ss20288/f1/logs/lapvote_%A_%a.out
# Lap-vote pilot (Codex review idea 2) on the fused A1 kNN (work/a1_mlpe/a1_knn_emb.npz), CPU only.
#   task 0: analysis/knn_lapid.py -> work/lapvote/a1_knn_emb_lap.npz (neighbour lap ids + repeated-vote stats)
#   tasks 1-3: wait for the lap file, then a1_hmm REFINE=2 LAPDEDUP=1 LAPBIN=10/25/100 -> chain_a1 pp
# Baseline = preds/A1_mlpe_r2 and preds/A1_mlpe_chain_pp (same inputs, LAPDEDUP=0). Compare with analysis/lapvote_compare.py.
# Submit: env -u SLURM_GET_USER_ENV sbatch hpc/lapvote_pilot.sbatch
set -euo pipefail
R=/scratch/ss20288/f1
E=$R/work/a1_mlpe
LV=$R/work/lapvote
LF=$LV/a1_knn_emb_lap.npz
mkdir -p $LV
cd $R/repo
PY=$R/env/bin/python
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then
  $PY -u -I analysis/knn_lapid.py $E $R/splits/folds.csv $LV/tmp_lap.npz emb $R/data
  mv $LV/tmp_lap.npz $LF
  exit 0
fi
for i in $(seq 1 60); do [ -f $LF ] && break; sleep 30; done
[ -f $LF ] || { echo "no lap file"; exit 1; }
BINS=(0 10 25 100); B=${BINS[$SLURM_ARRAY_TASK_ID]}
O=$R/preds/A1_mlpe_r2_lap$B
NW=22
echo "=== a1_hmm LAPBIN=$B ($(date '+%T'))"
A1_LAPFILE=$LF $PY -u -I src/a1_hmm.py $E $R/data $O emb $NW REFINE=2 LAPDEDUP=1 LAPBIN=$B
echo "=== chain_a1 ($(date '+%T'))"
A1_LAPFILE=$LF CHAIN_PATH=pp $PY -u -I src/chain_a1.py $E $R/data $O $R/work/overlap/pairs_same.csv \
  $R/preds/A1_mlpe_chain_pp_lap$B emb $NW REFINE=2 LAPDEDUP=1 LAPBIN=$B
echo "=== compare ($(date '+%T'))"
$PY -I analysis/lapvote_compare.py $R/splits/folds.csv $R/preds/A1_mlpe_r2/eval_oof.csv $O/eval_oof.csv
$PY -I analysis/lapvote_compare.py $R/splits/folds.csv $R/preds/A1_mlpe_chain_pp/eval_oof.csv $R/preds/A1_mlpe_chain_pp_lap$B/eval_oof.csv
echo "done ($(date '+%T'))"
