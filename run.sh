#!/bin/bash
# Seen-circuit pipeline from cached features to the final submission (sub_v5o.csv). CPU only; every stage skips
# when its output exists, so a rerun resumes. See README.md for the cached inputs and how each was made.
#
#   DATA=<competition data> CACHE=<cached features> OUT=<work dir> [PY=python] [NPROC=24] bash run.sh
#
# CACHE layout:
#   emb/a1_frames.npz, emb/a1_knn_emb.npz           fused A1 frame descriptors + kNN (src/fuse_pe.py, src/a1_knn.py; GPU)
#   pairs_same.csv, test_overlap_labels.csv         shared-footage pairs / test copy labels (src/overlap_*.py)
#   speed_folds.npz, test_speed.npz,                audio speed: fold OOF, holdout + test, adapted test
#     audio_adapt_test_speed.npz                    (src/audio_speed.py, src/audio_adapt.py; GPU)
#   thumbs/{train,test}/<clip>.npy                  96x24 frame thumbnails (src/thumbs.py)
#   sift/sift_ends, sift/sift_ends_v5m              SIFT end matches (src/sift_ends.py)
#   align/align_seg{2,1,4}  (optional)              frame alignment; computed here when absent
# RECOMPUTE_ANCHORS=1 rebuilds the anchor rows (base stacker + src/anchor_seen.py) instead of inputs/anchor_rows_v5m.csv.
set -euo pipefail
: "${DATA:?}" "${CACHE:?}" "${OUT:?}"
PY=${PY:-python}
NPROC=${NPROC:-24}
SRC=$(cd "$(dirname "$0")" && pwd)/src
IN=$(cd "$(dirname "$0")" && pwd)/inputs
mkdir -p "$OUT"
cd "$OUT"
step() { echo "=== $1 ($(date '+%T'))"; }
have() { [ -s "$1" ] && echo "  have $1"; }

step "A1 HMM + chain"
have a1_hmm/test.parquet || $PY -u -I "$SRC/a1_hmm.py" "$CACHE/emb" "$DATA" a1_hmm "$NPROC"
have a1/test.parquet || $PY -u -I "$SRC/chain_a1.py" "$CACHE/emb" "$DATA" a1_hmm "$CACHE/pairs_same.csv" a1 "$NPROC"
have rows/a1_test.csv || $PY -u -I "$SRC/a1_rows.py" a1 "$DATA" "$CACHE/test_overlap_labels.csv" "$IN/unseen_rows_v4m.csv" rows

step "path_audio"
mkdir -p pa
have pa/oof.csv || $PY -u -I "$SRC/path_audio.py" oof "$DATA" rows/a1_oof.csv "$CACHE/speed_folds.npz" pa/oof.csv
have pa/ho.csv || $PY -u -I "$SRC/path_audio.py" holdout "$DATA" rows/a1_holdout.parquet "$CACHE/test_speed.npz" pa/ho.csv
have pa/test.csv || $PY -u -I "$SRC/path_audio.py" test "$DATA" rows/a1_test.csv "$CACHE/test_speed.npz" pa/test.csv

step "frame alignment"
ALIGN=""
for s in 2 1 4; do
  d=$CACHE/align/align_seg$s
  if [ ! -d "$d" ]; then
    d=$OUT/align/align_seg$s
    tracks=$($PY -c "import pandas as pd; print(*sorted(pd.read_csv('$DATA/train.csv').track.unique()))")
    for t in $tracks; do for k in 0 1 2; do
      [ -s "$d/align_${t}_$k.csv" ] || echo "$t $k"
    done; done | xargs -P "$NPROC" -n 2 sh -c "OMP_NUM_THREADS=1 $PY -u -I '$SRC/frame_align.py' '$DATA' '$CACHE/thumbs' rows \
      '$CACHE/speed_folds.npz' '$CACHE/test_speed.npz' $s '$d' \"\$0\" \"\$1\" 3 > /dev/null"
  fi
  ALIGN=${ALIGN:+$ALIGN:}$d
done
echo "  $ALIGN"

STACK=("$DATA" pa/oof.csv "$CACHE/speed_folds.npz" pa/ho.csv "$CACHE/test_speed.npz" pa/test.csv "$ALIGN")
ANCHORS=$IN/anchor_rows_v5m.csv
if [ "${RECOMPUTE_ANCHORS:-0}" = 1 ]; then  # how the frozen rows were made (see README: not bit-exact)
  step "base stacker -> anchors"
  have stack_base.csv || OMP_NUM_THREADS=$NPROC $PY -u -I "$SRC/end_stack.py" "${STACK[@]}" stack_base.csv
  have sub_base.csv || $PY -I "$SRC/assemble.py" "$DATA" stack_base.csv "$IN/exact_footage_638.csv" "$IN/unseen_rows_v4m.csv" sub_base.csv
  have anchor_rows.csv || $PY -u -I "$SRC/anchor_seen.py" "$DATA" "$CACHE/thumbs" sub_base.csv \
    "$CACHE/audio_adapt_test_speed.npz" "$IN/overlap_detect.csv" anchor_rows.csv
  ANCHORS=anchor_rows.csv
fi

step "final stacker (span + SIFT) -> telemetry path shape -> assemble -> exact-footage xy"
have stack.csv || OMP_NUM_THREADS=$NPROC $PY -u -I "$SRC/end_stack.py" "${STACK[@]}" stack.csv \
  "$CACHE/sift/sift_ends:$CACHE/sift/sift_ends_v5m"
have stack_shape.csv || OMP_NUM_THREADS=1 $PY -u -I "$SRC/path_shape.py" "$DATA" stack.csv stack_shape.csv "$NPROC"
have sub_anchored.csv || $PY -I "$SRC/assemble.py" "$DATA" stack_shape.csv "$IN/exact_footage_638.csv" \
  "$IN/unseen_rows_v4m.csv" sub_anchored.csv "$ANCHORS" "$IN/overlap_detect.csv"
have sub_v5o.csv || $PY -I "$SRC/exact_xy.py" "$DATA" sub_anchored.csv "$IN/exact_footage_638.csv" \
  "$IN/overlap_detect.csv" sub_v5o.csv
md5sum sub_v5o.csv 2>/dev/null || md5 sub_v5o.csv
