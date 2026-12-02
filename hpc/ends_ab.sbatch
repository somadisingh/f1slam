#!/bin/bash
#SBATCH -J f1endsab
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH -t 00:50:00
#SBATCH --array=0-2
#SBATCH -o /scratch/ss20288/f1/logs/endsab_%A_%a.out
# Ends A/B on the v5m inputs (Codex review: direct span target; drop the audio refit of the ends on seen rows).
#   task 0: SPAN_MODE=1 (end shift = start shift + direct span-residual model), v5m rows
#   task 1: SPAN_MODE=2 (mean of the separate end model and start + span), v5m rows
#   task 2: SPAN_MODE=0 on path_audio rows rebuilt with WF=0 (ends stay A1's; path still audio-fitted)
# Each task: [path_audio] -> end_stack (OOF + holdout report, OOF_OUT) -> assemble -> seam_fix -> anchor_seen (cached)
#   -> merge -> seam_fix -> compare with v5m. PATH_TARGET_DT=0.02 as in v5m, so only the tested change differs.
# Paired OOF vs v5m: analysis/lapvote_compare.py folds.csv rebuild/timing_dt0.02/oof_diag.csv <W2>/oof_diag.csv
# Submit: env -u SLURM_GET_USER_ENV sbatch hpc/ends_ab.sbatch
set -euo pipefail
R=/scratch/ss20288/f1
A=$R/release_assets
W=$R/rebuild/mlpe_v5m                       # v5m inputs (read only)
REL_SUBS=$R/rebuild/teammate_subs
PY=$R/env/bin/python
AL=$R/rebuild/mlpe/align
DT=0.02
SMS=(1 2 0); SM=${SMS[$SLURM_ARRAY_TASK_ID]}
NAMES=(span1 span2 wf0); W2=$R/rebuild/endsab_${NAMES[$SLURM_ARRAY_TASK_ID]}
ROWS=$W
mkdir -p $W2/anchors $W2/preds/end_stack
cp -n $W/anchors/anchors_test.npz $W2/anchors/ 2>/dev/null || true
export ROOT=$R REPO=$R/repo DATA=$R/data PY ASSETS=$A OUT=$W2 THUMBS=$R/work/thumbs_u8 ALIGN_ROOT=$R/rebuild/mlpe/align \
       SPEED_FOLDS=$A/speed_folds.npz SPEED_TEST=$A/test_speed.npz A1_OOF=$R/rebuild/inputs_mlpe/a1_oof.csv \
       A1_HO=$R/rebuild/inputs_mlpe/a1_holdout.parquet A1_TEST=$R/rebuild/inputs_mlpe/a1_test.csv
cd $R/repo
if [ "$SLURM_ARRAY_TASK_ID" = 2 ]; then
  ROWS=$W2
  echo "=== path_audio WF=0 ($(date '+%T'))"
  env -u MAXDEV -u WE -u SAVE RATE=1 FSFE=1 WF=0 W=0.7 ROWS_OUT=$W2/oof_rows_v4e.csv \
    $PY -u -I analysis/path_audio.py oof $DATA $A1_OOF $SPEED_FOLDS $REPO/splits/folds.csv
  env -u MAXDEV -u WE -u SAVE RATE=1 FSFE=1 WF=0 W=0.7 ROWS_OUT=$W2/ho_rows_v4e.csv \
    $PY -u -I analysis/path_audio.py holdout $DATA $A1_HO $SPEED_TEST
  env -u MAXDEV -u SAVE -u ROWS_OUT RATE=1 W=0.7 FSFE=1 WF=0 WE=1 \
    $PY -u -I analysis/path_audio.py build $DATA $A1_TEST $SPEED_TEST $W2/sub_v4e_pathaudio_ends.csv seen
fi
echo "=== end_stack SPAN_MODE=$SM rows=$ROWS ($(date '+%T'))"
env -u NOISE_TR -u NOISE -u ALIGN_KS -u RATE OMP_NUM_THREADS=24 ITER=600 LR=0.03 LEAF=63 AUD=0 FIT=1 PATH_STACK=1 \
  BEST_A=1.0 A=1.0 ALIGN=$AL/align_seg2full:$AL/align_seg1full:$AL/align_seg4full PATH_TARGET_DT=$DT SPAN_MODE=$SM \
  OOF_OUT=$W2/oof_diag.csv \
  $PY -u -I analysis/end_stack.py $R/data $ROWS/oof_rows_v4e.csv $A/speed_folds.npz $ROWS/ho_rows_v4e.csv $A/test_speed.npz \
  $ROWS/sub_v4e_pathaudio_ends.csv $W2/sub_v4h2_3align.csv
echo "=== assemble ($(date '+%T'))"
STEPS=assemble V4J_CSV=$REL_SUBS/sub_v4m_anchor.csv V4J_OUT=$W2/sub_v5l_raw.csv bash $R/repo/hpc/rebuild_v4e_v4j.sh
cd $W2
ln -sfn $R/repo repo; ln -sfn $R/data data; ln -sf $A/overlap_detect.csv preds/end_stack/overlap_detect.csv
$PY -I repo/analysis/seam_fix.py sub_v5l_raw.csv sub_v5l.csv
OVERLAP=$A/overlap_detect.csv REL=0.02 SB=3 PATH_ANCHOR=0 REUSE=1 \
  $PY -u -I repo/src/anchor_seen.py $R/data $R/work/thumbs_u8 sub_v5l.csv $A/audio_adapt_test_speed.npz anchors test
mv anchors/seen_anchor_rows.csv anchors/rows_v5l.csv
$PY -I repo/analysis/merge_anchor_rows.py sub_v5l.csv anchors/rows_v5l.csv sub_v5m_raw.csv
$PY -I repo/analysis/seam_fix.py sub_v5m_raw.csv sub_v5m.csv
echo "=== compare with v5m ($(date '+%T'))"
md5sum sub_v5m.csv $W/sub_v5m.csv
$PY -I - sub_v5m.csv $W/sub_v5m.csv $R/data/train.csv <<'PYEOF'
import sys, numpy as np, pandas as pd
a, b = pd.read_csv(sys.argv[1]).set_index("clip_id"), pd.read_csv(sys.argv[2]).set_index("clip_id")
seen = b.track.isin(set(pd.read_csv(sys.argv[3]).track)).reindex(a.index).to_numpy()
v = [c for c in b.columns if c != "track"]
d = (a[v] - b.loc[a.index, v]).abs()
print("unseen rows identical:", bool(d[~seen].max().max() == 0), "| track agrees:", bool((a.track == b.track.reindex(a.index)).all()))
print("seen rows changed:", int((d[seen].max(axis=1) > 1e-6).sum()), "of", int(seen.sum()),
      "| ends max |d|", float(d[seen][["fraction_start", "fraction_end"]].max().max()))
xy = np.hypot(a.loc[seen, [f"x{i}" for i in range(1, 7)]].to_numpy() - b.loc[a.index[seen], [f"x{i}" for i in range(1, 7)]].to_numpy(),
              a.loc[seen, [f"y{i}" for i in range(1, 7)]].to_numpy() - b.loc[a.index[seen], [f"y{i}" for i in range(1, 7)]].to_numpy())
print(f"path point moves (m): median {np.median(xy):.3f}, p90 {np.percentile(xy, 90):.3f}, max {xy.max():.3f}")
PYEOF
echo "=== paired OOF vs v5m ($(date '+%T'))"
$PY -I $R/repo/analysis/lapvote_compare.py $R/repo/splits/folds.csv $R/rebuild/timing_dt0.02/oof_diag.csv $W2/oof_diag.csv
echo "done ($(date '+%T'))"
