#!/bin/bash
#SBATCH -J f1x_arm
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 1:30:00
#SBATCH -o /scratch/pa2753/f1/work/addons2/logs/arm_%x_%j.out
# One stacker add-on arm on the Torch v5m base with repo_x (copy of repo_b + opt-in flags), then telemetry shape w=1
# (oof/ho/test) and the paired eval against v5n (work/addons/span2_sift/*_shape_w1.0.csv).
# usage (race): race_submit.sh cpu work/addons2/f1x_arm.sbatch <name> [VAR=value ...]   defaults SPAN_MODE=2 SIFT=<v5n dirs>
set -euo pipefail
R=/scratch/pa2753/f1; W=$R/work/v5m_torch; X=$R/work/addons2; V=$R/work/addons/span2_sift
N=${1:?name}; shift
export SPAN_MODE=2 SIFT=$R/work/sift_ends:$R/work/sift_ends_v5m
for kv in "$@"; do export "$kv"; done
mkdir -p $X/$N; echo "arm $N env: SPAN_MODE=$SPAN_MODE SIFT=$SIFT $* ($(date))"
source $W/env.sh; REPO=$X/repo_x
ALIGN=${ALIGN:-$ALIGN_ROOT/align_seg2full:$ALIGN_ROOT/align_seg1full:$ALIGN_ROOT/align_seg4full}
cd $REPO
OOF_OUT=$X/$N/oof.csv HO_OUT=$X/$N/ho.csv OMP_NUM_THREADS=16 ITER=${ITER:-600} LR=${LR:-0.03} LEAF=${LEAF:-63} AUD=0 FIT=1 PATH_STACK=1 BEST_A=1.0 A=1.0 ALIGN="$ALIGN" PATH_TARGET_DT=0.02 \
  $PY -u -I analysis/end_stack.py $DATA $W/pa/oof_rows_v4e.csv $SPEED_FOLDS $W/pa/ho_rows_v4e.csv $SPEED_TEST $W/pa/sub_v4e_pathaudio_ends.csv $X/$N/stack.csv > $X/$N/stack.log 2>&1
grep -E "ends\+path|holdout|folds" $X/$N/stack.log | grep -v Warning | tail -8
if [ "${NOSHAPE:-0}" != 1 ]; then
for k in oof ho test; do
  case $k in oof) IN=oof.csv; OUT=oof_s.csv;; ho) IN=ho.csv; OUT=ho_s.csv;; test) IN=stack.csv; OUT=stack_s.csv;; esac
  env -u RATE OMP_NUM_THREADS=1 THREADS=16 APPLY_IN=$X/$N/$IN APPLY_OUT=$X/$N/$OUT APPLY_W=1.0 APPLY_KIND=$k $PY -u -I analysis/path_shape_tel.py $DATA - > /dev/null
done
fi
for S in oof ho; do
  echo "=== eval $S"
  $PY -u -I analysis/addon_eval.py $DATA $S $X/eval v5n=$V/${S}_shape_w1.0.csv $N=$X/$N/${S}_s.csv 2>&1 | grep -v Warning
done
