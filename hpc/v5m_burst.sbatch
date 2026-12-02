#!/bin/bash
#SBATCH --job-name=f1v5m
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/ss20288/f1/logs/v5m_%j.out
# v4m's recipe on the new A1 (TAG): v4l seen pipeline (path_audio RATE=1 FSFE=1 WF=0.5 W=0.7 -> v4h stacker on the
# TAG alignment runs) + 638 exact-footage rows + v4m's unseen rows (lap-seam fixed) -> seam fix -> partial train-footage
# anchors (src/anchor_seen.py test, REL=0.02 SB=3 PATH_ANCHOR=0, docs/trackB_log.md section 21) -> seam fix.
# The anchor speed file is picked by reproducing v4m's anchored rows from v4l (test_speed vs audio_adapt_test_speed).
# Path points and the v4l anchor check run first; then it waits for the TAG alignment array. First copy to start takes the lock.
# CPU only (n2c48m24, 24 cpu / 23.5 GB nodes): end_stack peaks at 1.8 GB RSS (sacct, job 51828), nothing here needs a GPU.
# Never put these on the A100 partitions (they bill GPU minutes; if ever needed there, account cs_gy_6643-2026fa only).
#   for a in cs_gy_6643-2026fa cs_gy_6923-2026fa cs_gy_9223_int3-2026fa; do
#     env -u SLURM_GET_USER_ENV sbatch -A $a --export=ALL,TAG=mlpe hpc/v5m_burst.sbatch; done
set -euo pipefail
R=/scratch/ss20288/f1
TAG=${TAG:-mlpe}
W=$R/rebuild/${TAG}_v5m
mkdir -p $W
# lock: first copy wins; a holder that is no longer in the queue (node reclaimed, not requeued) is taken over once
if mkdir $W/.lock 2>/dev/null; then echo $SLURM_JOB_ID > $W/.lock/job
else
  h=$(cat $W/.lock/job 2>/dev/null || true)
  if [ "$h" != "$SLURM_JOB_ID" ]; then
    if [ -n "$h" ] && squeue -h -j "$h" 2>/dev/null | grep -q .; then echo "another copy ($h) holds the lock"; exit 0; fi
    mkdir $W/.lock/takeover_$h 2>/dev/null || { echo "another copy took over from $h"; exit 0; }
    echo $SLURM_JOB_ID > $W/.lock/job; echo "took over the lock from dead job $h"
  fi
fi
for j in $(squeue -u $USER -h -n f1v5m -o %i); do [ "$j" != "$SLURM_JOB_ID" ] && scancel $j || true; done
A=$R/release_assets
REL_SUBS=$R/rebuild/teammate_subs          # sub_v4l_rate_lagc_seam.csv, sub_v4m_anchor.csv (output/sub on track-b)
PY=$R/env/bin/python
L=$R/rebuild/$TAG/align/.locks
export ROOT=$R REPO=$R/repo DATA=$R/data PY ASSETS=$A THUMBS=$R/work/thumbs_u8 OUT=$W ALIGN_ROOT=$R/rebuild/$TAG/align \
       SPEED_FOLDS=$A/speed_folds.npz SPEED_TEST=$A/test_speed.npz \
       A1_OOF=$R/rebuild/inputs_$TAG/a1_oof.csv A1_HO=$R/rebuild/inputs_$TAG/a1_holdout.parquet \
       A1_TEST=$R/rebuild/inputs_$TAG/a1_test.csv
cd $R/repo
echo "=== path_audio RATE=1 ($(date '+%T'))"
[ -f $W/oof_rows_v4e.csv ] || env -u MAXDEV -u WE -u SAVE RATE=1 FSFE=1 WF=0.5 W=0.7 ROWS_OUT=$W/oof_rows_v4e.csv \
  $PY -u -I analysis/path_audio.py oof $DATA $A1_OOF $SPEED_FOLDS $REPO/splits/folds.csv
[ -f $W/ho_rows_v4e.csv ] || env -u MAXDEV -u WE -u SAVE RATE=1 FSFE=1 WF=0.5 W=0.7 ROWS_OUT=$W/ho_rows_v4e.csv \
  $PY -u -I analysis/path_audio.py holdout $DATA $A1_HO $SPEED_TEST
[ -f $W/sub_v4e_pathaudio_ends.csv ] || env -u MAXDEV -u SAVE -u ROWS_OUT RATE=1 W=0.7 FSFE=1 WF=0.5 WE=1 \
  $PY -u -I analysis/path_audio.py build $DATA $A1_TEST $SPEED_TEST $W/sub_v4e_pathaudio_ends.csv seen
# seam_fix.py / merge_anchor_rows.py use paths relative to the cwd (repo/src, data/, preds/end_stack/overlap_detect.csv)
cd $W
ln -sfn $R/repo repo; ln -sfn $R/data data; mkdir -p preds/end_stack; ln -sf $A/overlap_detect.csv preds/end_stack/overlap_detect.csv
echo "=== anchors ($(date '+%T'))"
mkdir -p anchors
for sp in test_speed audio_adapt_test_speed; do
  [ -f anchors/rows_v4l_$sp.csv ] || { OVERLAP=$A/overlap_detect.csv REL=0.02 SB=3 PATH_ANCHOR=0 \
    $PY -u -I repo/src/anchor_seen.py $R/data $R/work/thumbs_u8 $REL_SUBS/sub_v4l_rate_lagc_seam.csv $A/$sp.npz anchors test
    mv anchors/seen_anchor_rows.csv anchors/rows_v4l_$sp.csv; }
done
SP=$($PY -I - $REL_SUBS/sub_v4m_anchor.csv anchors <<'PYEOF'
import sys, pandas as pd
m = pd.read_csv(sys.argv[1]).set_index("clip_id")
cols = ["fraction_start", "fraction_end"]
best = None
for sp in ("test_speed", "audio_adapt_test_speed"):
    r = pd.read_csv(f"{sys.argv[2]}/rows_v4l_{sp}.csv").set_index("clip_id")
    ov = pd.read_csv("preds/end_stack/overlap_detect.csv").set_index("clip_id").score
    r = r[ov.reindex(r.index).fillna(0) < 0.995]
    d = (r[cols] - m.loc[r.index, cols]).abs().to_numpy()
    print(f"{sp}: {len(r)} rows, |d| vs v4m max {d.max():.2e} median {pd.Series(d.ravel()).median():.2e}", file=sys.stderr)
    if best is None or d.max() < best[0]:
        best = (d.max(), sp)
print(best[1])
PYEOF
)
echo "anchor speed: $SP"
cd $W
until [ "$(ls $L/*/done 2>/dev/null | wc -l)" = 180 ]; do echo "waiting for alignment ($(ls $L/*/done 2>/dev/null | wc -l)/180)"; sleep 60; done
cd $R/repo
echo "=== stacker + assemble with v4m unseen rows ($(date '+%T'))"
[ -f $W/sub_v5l_raw.csv ] || STEPS="end_stack assemble" V4J_CSV=$REL_SUBS/sub_v4m_anchor.csv V4J_OUT=$W/sub_v5l_raw.csv \
  bash $R/repo/hpc/rebuild_v4e_v4j.sh
cd $W
echo "=== seam fix ($(date '+%T'))"
$PY -I repo/analysis/seam_fix.py sub_v5l_raw.csv sub_v5l.csv
OVERLAP=$A/overlap_detect.csv REL=0.02 SB=3 PATH_ANCHOR=0 \
  $PY -u -I repo/src/anchor_seen.py $R/data $R/work/thumbs_u8 sub_v5l.csv $A/$SP.npz anchors test
mv anchors/seen_anchor_rows.csv anchors/rows_v5l.csv
$PY -I repo/analysis/merge_anchor_rows.py sub_v5l.csv anchors/rows_v5l.csv sub_v5m_raw.csv
$PY -I repo/analysis/seam_fix.py sub_v5m_raw.csv sub_v5m.csv
echo "=== compare ($(date '+%T'))"
$PY -I - sub_v5m.csv $REL_SUBS/sub_v4m_anchor.csv $R/data/train.csv <<'PYEOF'
import sys, pandas as pd
a, b = pd.read_csv(sys.argv[1]).set_index("clip_id"), pd.read_csv(sys.argv[2]).set_index("clip_id")
seen = b.track.isin(set(pd.read_csv(sys.argv[3]).track))
v = [c for c in b.columns if c != "track"]
d = (a[v] - b.loc[a.index, v]).abs()
print("unseen rows identical:", bool((d[~seen.reindex(a.index).values].max().max()) == 0))
print("seen rows changed:", int((d[seen.reindex(a.index).values].max(axis=1) > 1e-6).sum()), "of", int(seen.sum()))
print("track agrees:", bool((a.track == b.track.reindex(a.index)).all()))
PYEOF
md5sum sub_v5l.csv sub_v5m.csv
