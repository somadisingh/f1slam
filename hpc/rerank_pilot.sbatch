#!/bin/bash
#SBATCH -J f1rerank
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH -t 00:50:00
#SBATCH --array=0-3
#SBATCH -o /scratch/ss20288/f1/logs/rerank_%A_%a.out
# Local-feature re-ranking pilot (analysis/rerank_lf.py; Codex review: seen localisation first), CPU only.
# 600 random OOF clips, top 8 distinct (lap, 25 m) candidates per sampled frame, SIFT + F-matrix inliers.
# Phases with marker files (resumable: resubmit the same script; finished outputs are skipped):
#   task 0 plans; all tasks extract features (shard k of 4), then match (shard k of 4); task 0 merges;
#   then task k runs a1_hmm with variant k and compares with preds/A1_mlpe_r2 on the 600 pilot clips.
# Needs work/rerank/a1_knn_emb_lapfr.npz (analysis/knn_lapid.py: nbr_lap + nbr_frame).
# Submit: env -u SLURM_GET_USER_ENV sbatch hpc/rerank_pilot.sbatch
set -euo pipefail
R=/scratch/ss20288/f1
E=$R/work/a1_mlpe
O=$R/work/rerank/pilot
LF=$R/work/rerank/a1_knn_emb_lapfr.npz
PY=$R/env/bin/python
RL="$PY -u -I $R/repo/analysis/rerank_lf.py"
k=$SLURM_ARRAY_TASK_ID; n=4
mkdir -p $O
cd $R/repo
waitfor() { for i in $(seq 1 90); do ok=1; for f in "$@"; do [ -f $f ] || ok=0; done; [ $ok = 1 ] && return 0; sleep 20; done; echo "timeout waiting for $*"; exit 1; }
if [ $k = 0 ] && [ ! -f $O/plan.npz ]; then N_CLIPS=600 M=8 SEED=0 $RL plan $E $LF $R/data $O; fi
waitfor $O/plan.npz
echo "=== feat $k ($(date '+%T'))"
[ -f $O/feat_done_$k ] || { WORKERS=24 $RL feat $E $R/data $O $k $n && touch $O/feat_done_$k; }
waitfor $O/feat_done_0 $O/feat_done_1 $O/feat_done_2 $O/feat_done_3
echo "=== match $k ($(date '+%T'))"
[ -f $O/match_$k.npz ] || WORKERS=24 $RL match $E $O $k $n
waitfor $O/match_0.npz $O/match_1.npz $O/match_2.npz $O/match_3.npz
if [ $k = 0 ] && [ ! -f $O/rr_inl.npz ]; then $RL merge $E $R/data $O $n 2>&1 | grep -v Warning; fi
waitfor $O/rr_inl.npz
VARS=("RRG=0.5" "RRG=1.0" "RRG=2.0" "RRG=1.0 RRONLY=1"); NAMES=(g05 g1 g2 g1only)
P=$R/preds/A1_rr_${NAMES[$k]}
echo "=== a1_hmm ${VARS[$k]} ($(date '+%T'))"
A1_RRFILE=$O/rr_inl.npz $PY -u -I src/a1_hmm.py $E $R/data $P emb 22 REFINE=2 ${VARS[$k]} | grep -E 'params|oof\]|per fold'
echo "=== compare on the pilot clips ($(date '+%T'))"
$PY -I analysis/lapvote_compare.py splits/folds.csv $R/preds/A1_mlpe_r2/eval_oof.csv $P/eval_oof.csv $O/plan_clips.csv \
  | grep -v '^20'
echo "done ($(date '+%T'))"
