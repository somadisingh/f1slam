#!/bin/bash
# Seen-circuit pipeline from cached features to the final submission (sub_v5r.csv). CPU only; every stage skips
# when its output exists, so a rerun resumes. See README.md for the cached inputs and how each was made.
# Builds three stacker arms on the seen rows and blends them:
#   v5n arm     fused-A1 rows -> path_audio -> frame_align -> stacker (span + SIFT) -> telemetry path shape
#   lap arm     the same chain on lap-vote A1 rows (src/knn_lapid.py, LAPDEDUP=1 LAPBIN=25)
#   bag arm     the v5n arm's inputs, stacker bagged (NBAG=5, MAXF=0.7) with donor-timing path features (src/donor_path.py)
# then src/blend.py (equal weights) -> assemble -> exact-footage xy -> sub_v5r.csv. sub_v5o.csv (v5n arm alone, the
# previous best) is written on the way.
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
#   align_lap/align_seg{2,1,4}  (optional)          the same for the lap arm's rows
# RECOMPUTE_ANCHORS=1 rebuilds the anchor rows (base stacker + src/anchor_seen.py) instead of inputs/anchor_rows_v5m.csv.
set -euo pipefail
: "${DATA:?}" "${CACHE:?}" "${OUT:?}"
PY=${PY:-python}
NPROC=${NPROC:-24}
ROOT=$(cd "$(dirname "$0")" && pwd)
SRC=$ROOT/src
IN=$ROOT/inputs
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

# frame alignment of a rows dir (seg 2, 1, 4 s), from CACHE/<name> when there, else computed under OUT/<name>;
# sets ALIGN to the three dirs joined by ":"
align() {  # $1 = rows dir, $2 = name
  ALIGN=""
  for s in 2 1 4; do
    d=$CACHE/$2/align_seg$s
    if [ ! -d "$d" ]; then
      d=$OUT/$2/align_seg$s
      tracks=$($PY -c "import pandas as pd; print(*sorted(pd.read_csv('$DATA/train.csv').track.unique()))")
      for t in $tracks; do for k in 0 1 2; do
        [ -s "$d/align_${t}_$k.csv" ] || echo "$t $k"
      done; done | xargs -P "$NPROC" -n 2 sh -c "OMP_NUM_THREADS=1 $PY -u -I '$SRC/frame_align.py' '$DATA' '$CACHE/thumbs' '$1' \
        '$CACHE/speed_folds.npz' '$CACHE/test_speed.npz' $s '$d' \"\$0\" \"\$1\" 3 > /dev/null"
    fi
    ALIGN=${ALIGN:+$ALIGN:}$d
  done
  echo "  $ALIGN"
}

step "frame alignment"
align rows align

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

SIFT="$CACHE/sift/sift_ends:$CACHE/sift/sift_ends_v5m"
step "v5n arm: final stacker (span + SIFT) -> telemetry path shape -> assemble -> exact-footage xy (sub_v5o.csv)"
have stack.csv || OMP_NUM_THREADS=$NPROC $PY -u -I "$SRC/end_stack.py" "${STACK[@]}" stack.csv "$SIFT"
have stack_shape.csv || OMP_NUM_THREADS=1 $PY -u -I "$SRC/path_shape.py" "$DATA" stack.csv stack_shape.csv "$NPROC"
have sub_anchored.csv || $PY -I "$SRC/assemble.py" "$DATA" stack_shape.csv "$IN/exact_footage_638.csv" \
  "$IN/unseen_rows_v4m.csv" sub_anchored.csv "$ANCHORS" "$IN/overlap_detect.csv"
have sub_v5o.csv || $PY -I "$SRC/exact_xy.py" "$DATA" sub_anchored.csv "$IN/exact_footage_638.csv" \
  "$IN/overlap_detect.csv" sub_v5o.csv

step "lap arm: lap-vote A1 -> path_audio -> frame alignment -> stacker -> path shape"
mkdir -p lap/pa
have lap/knn_lap.npz || $PY -u -I "$SRC/knn_lapid.py" "$CACHE/emb" "$ROOT/splits/folds.csv" lap/knn_lap.npz emb "$DATA"
export A1_LAPFILE=$OUT/lap/knn_lap.npz
have lap/a1_hmm/test.parquet || LAPDEDUP=1 LAPBIN=25 $PY -u -I "$SRC/a1_hmm.py" "$CACHE/emb" "$DATA" lap/a1_hmm "$NPROC"
have lap/a1/test.parquet || LAPDEDUP=1 LAPBIN=25 $PY -u -I "$SRC/chain_a1.py" "$CACHE/emb" "$DATA" lap/a1_hmm \
  "$CACHE/pairs_same.csv" lap/a1 "$NPROC"
unset A1_LAPFILE
have lap/rows/a1_test.csv || $PY -u -I "$SRC/a1_rows.py" lap/a1 "$DATA" "$CACHE/test_overlap_labels.csv" \
  "$IN/unseen_rows_v4m.csv" lap/rows
have lap/pa/oof.csv || $PY -u -I "$SRC/path_audio.py" oof "$DATA" lap/rows/a1_oof.csv "$CACHE/speed_folds.npz" lap/pa/oof.csv
have lap/pa/ho.csv || $PY -u -I "$SRC/path_audio.py" holdout "$DATA" lap/rows/a1_holdout.parquet "$CACHE/test_speed.npz" \
  lap/pa/ho.csv
have lap/pa/test.csv || $PY -u -I "$SRC/path_audio.py" test "$DATA" lap/rows/a1_test.csv "$CACHE/test_speed.npz" lap/pa/test.csv
align lap/rows align_lap
have lap/stack.csv || OMP_NUM_THREADS=$NPROC $PY -u -I "$SRC/end_stack.py" "$DATA" lap/pa/oof.csv "$CACHE/speed_folds.npz" \
  lap/pa/ho.csv "$CACHE/test_speed.npz" lap/pa/test.csv "$ALIGN" lap/stack.csv "$SIFT"
have lap/stack_shape.csv || OMP_NUM_THREADS=1 $PY -u -I "$SRC/path_shape.py" "$DATA" lap/stack.csv lap/stack_shape.csv "$NPROC"

step "bag arm: donor-timing features -> bagged stacker -> path shape"
mkdir -p bag
for k in oof ho test; do
  have bag/don_$k.csv || $PY -u -I "$SRC/donor_path.py" "$DATA" pa/$k.csv $k bag/don_$k.csv "$NPROC"
done
have bag/stack.csv || NBAG=5 MAXF=0.7 DONOR=bag/don_oof.csv:bag/don_ho.csv:bag/don_test.csv OMP_NUM_THREADS=$NPROC \
  $PY -u -I "$SRC/end_stack.py" "${STACK[@]}" bag/stack.csv "$SIFT"
have bag/stack_shape.csv || OMP_NUM_THREADS=1 $PY -u -I "$SRC/path_shape.py" "$DATA" bag/stack.csv bag/stack_shape.csv "$NPROC"

step "blend (v5n + lap + bag, equal weights) -> assemble -> exact-footage xy (sub_v5r.csv)"
have blend.csv || $PY -I "$SRC/blend.py" blend.csv stack_shape.csv lap/stack_shape.csv bag/stack_shape.csv
have sub_v5r_anchored.csv || $PY -I "$SRC/assemble.py" "$DATA" blend.csv "$IN/exact_footage_638.csv" \
  "$IN/unseen_rows_v4m.csv" sub_v5r_anchored.csv "$ANCHORS" "$IN/overlap_detect.csv"
have sub_v5r.csv || $PY -I "$SRC/exact_xy.py" "$DATA" sub_v5r_anchored.csv "$IN/exact_footage_638.csv" \
  "$IN/overlap_detect.csv" sub_v5r.csv
md5sum sub_v5o.csv sub_v5r.csv 2>/dev/null || md5 sub_v5o.csv sub_v5r.csv
