#!/bin/bash
#SBATCH -J f1timing
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH -t 00:25:00
#SBATCH --array=0-1
#SBATCH -o /scratch/ss20288/f1/logs/timing_%A_%a.out
# Path-timing fix A/B on the v5m inputs (docs/pipeline_scan.md section 7). Both tasks score against truth at q * duration_s.
#   task 0: PATH_TARGET_DT=0.02  (v5m's old path-head targets; its test rows must reproduce sub_v5m.csv md5 02abf6e6...)
#   task 1: PATH_TARGET_DT=0     (fixed targets) -> candidate submission
# Each task: end_stack (OOF + holdout report, OOF_OUT diagnostics) -> assemble (638 exact + v4m unseen rows) -> seam_fix
#   -> anchor_seen (cached anchors_test.npz) -> merge_anchor_rows -> seam_fix, exactly as the tail of hpc/v5m_burst.sbatch.
# Submit: env -u SLURM_GET_USER_ENV sbatch hpc/timing_burst.sbatch
set -euo pipefail
R=/scratch/ss20288/f1
A=$R/release_assets
W=$R/rebuild/mlpe_v5m                       # v5m inputs (read only)
REL_SUBS=$R/rebuild/teammate_subs
PY=$R/env/bin/python
AL=$R/rebuild/mlpe/align
DTS=(0.02 0); DT=${DTS[$SLURM_ARRAY_TASK_ID]}
W2=$R/rebuild/timing_dt$DT
mkdir -p $W2/anchors $W2/preds/end_stack
cp -n $W/anchors/anchors_test.npz $W2/anchors/ 2>/dev/null || true
export ROOT=$R REPO=$R/repo DATA=$R/data PY ASSETS=$A OUT=$W2 THUMBS=$R/work/thumbs_u8 ALIGN_ROOT=$R/rebuild/mlpe/align \
       SPEED_FOLDS=$A/speed_folds.npz SPEED_TEST=$A/test_speed.npz A1_OOF=$R/rebuild/inputs_mlpe/a1_oof.csv \
       A1_HO=$R/rebuild/inputs_mlpe/a1_holdout.parquet A1_TEST=$R/rebuild/inputs_mlpe/a1_test.csv
cd $R/repo
echo "=== end_stack PATH_TARGET_DT=$DT ($(date '+%T'))"
env -u NOISE_TR -u NOISE -u ALIGN_KS -u RATE OMP_NUM_THREADS=24 ITER=600 LR=0.03 LEAF=63 AUD=0 FIT=1 PATH_STACK=1 \
  BEST_A=1.0 A=1.0 ALIGN=$AL/align_seg2full:$AL/align_seg1full:$AL/align_seg4full PATH_TARGET_DT=$DT \
  OOF_OUT=$W2/oof_diag.csv \
  $PY -u -I analysis/end_stack.py $R/data $W/oof_rows_v4e.csv $A/speed_folds.npz $W/ho_rows_v4e.csv $A/test_speed.npz \
  $W/sub_v4e_pathaudio_ends.csv $W2/sub_v4h2_3align.csv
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
echo "done ($(date '+%T'))"
