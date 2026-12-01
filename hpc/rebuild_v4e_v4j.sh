#!/usr/bin/env bash
# Rebuild Track B v4e -> v4h -> v4j with a NEW A1 (seen-circuit rows), keeping v4j's unseen-circuit rows as they are.
#
# These are the commands as they were run on Torch (/scratch/pa2753/f1) on 2026-12-01, turned into variables.
# Verification on Torch (read-only on the original data, outputs under work/rebuild_check/script_test/): this very file was run with the
# ORIGINAL A1 inputs and EXPECT_ORIG=1 (Slurm job 25343829, 16 cpu / 96 GB, 7.5 min): v4e_oof, v4e_holdout, v4e_build, assemble reproduce the original
# md5s byte for byte, end_stack reproduces every seen row exactly (whole-file md5 differs only in the unseen rows, see step_end_stack), and the final
# file has md5 7ad1ba6f75976133f1d8a33df3869c01 = output/sub/sub_v4j_unseenstack.csv. Also byte-identical to the original: align_task SEG=2 task 8
# (job 25343830, 2 min) and thumbs_shard for one train and one test clip (job 25343831). NOT re-run: the full thumbs array and the SEG=1 / SEG=4
# arrays (evidence there: sacct SubmitLine, logs, and the stacker reproducing from their stored outputs). With a new A1 the md5s will of course differ.
#
# Pipeline (what depends on A1 is marked A1):
#   v4e_oof / v4e_holdout   path_audio.py: audio-shaped path points + start/end refit on A1 rows -> oof_rows / ho_rows   A1
#   v4e_build               path_audio.py build on the A1 test rows (seen circuits only)       -> sub_v4e                A1
#   thumbs (array)          per-frame 96x24 thumbnails of all train + test clips                  fixed, A1-independent
#   align_task (3 x 60)     frame_align.py SEG 2 / 1 / 4: search +-30 m around the A1 start/end    A1 (start/end guess)
#   end_stack               residual HGB stacker on ends + six path points (uses v4e rows + align)                    A1
#   assemble                seen rows from the stacker + 638 exact-footage rows at copied labels + v4j unseen rows
#
# Usage:  A1_OOF=... A1_HO=... A1_TEST=... ROOT=... bash rebuild_v4e_v4j.sh        (STEPS="step step ..." to select)
#   default STEPS : check v4e_oof v4e_holdout v4e_build end_stack assemble   (align / thumbs are Slurm arrays, see below)
#   array steps   : STEPS=thumbs_shard (array 0-15)  and  STEPS=align_task with SEG=2|1|4 (array 0-59), see the sbatch lines.
#
# Code: git repo of this project at HEAD (10680cb) reproduces everything below. The exact historical versions were
#   analysis/path_audio.py  be95fea (+ROWS_OUT lines of 10:38Z, committed 9f2ee1e); HEAD identical when RATE is unset (default off)
#   src/frame_align.py      9f2ee1e logic (seg runs started before QPTS existed); HEAD identical when QPTS is unset (default off)
#   analysis/end_stack.py   75a011d (unchanged to HEAD)       src/thumbs.py 9f2ee1e (unchanged)
# The Torch repo/ copy is NOT a git checkout but md5-identical to HEAD for path_audio.py, frame_align.py, end_stack.py, thumbs.py.
set -euo pipefail

# ------------------------------------------------------------------------------------------------ roots and tools
ROOT=${ROOT:-/scratch/$USER/f1}            # project root: must contain data/ and repo/ side by side (path_audio holdout reads ../repo/splits)
REPO=${REPO:-$ROOT/repo}                   # checkout of this repo (needs analysis/, src/, splits/folds.csv)
DATA=${DATA:-$ROOT/data}                   # train.csv, train_telemetry.csv, tracks/*, train/*.mp4, validation/*.mp4 (= test clips), sample_submission.csv
PY=${PY:-$ROOT/env/bin/python}             # numpy, pandas, scikit-learn (HGB), pyarrow; thumbs also av + opencv
OUT=${OUT:-$ROOT/rebuild}                  # everything this script writes goes here
THUMBS=${THUMBS:-$ROOT/work/thumbs_u8}     # thumbnails: $THUMBS/{train,test}/<clip_id>.npy, 24 GB
ALIGN_ROOT=${ALIGN_ROOT:-$OUT/align}       # frame_align outputs: $ALIGN_ROOT/align_seg{2,1,4}full/align_<track>_<chunk>.csv
EXPECT_ORIG=${EXPECT_ORIG:-0}              # 1: compare outputs with the md5s of the original run (only valid with the ORIGINAL A1 inputs)

# ------------------------------------------------------------------------------------------------ FIXED artifacts (release assets)
ASSETS=${ASSETS:-$ROOT/release_assets}     # downloaded release / Downloads drop; rename the variables if the asset names differ
SPEED_FOLDS=${SPEED_FOLDS:-$ASSETS/speed_folds.npz}   # preds/audio_speed/speed_folds.npz md5 cb1d1587358fab710cc7d945c3c433f1: fold-trained audio speed of the 13,066 train clips (keys clip_ids, offsets, speed fp16)
SPEED_TEST=${SPEED_TEST:-$ASSETS/test_speed.npz}      # preds/audio_speed/test_speed.npz  md5 9f3550982d77ceeb2edd295977d4e855: 12,614 clips; split==1 are the 10,440 test clips, split==0 the 2,174 holdout clips
                                                      #   (there is NO separate holdout speed file; holdout mode reads the split==0 part of this file)
#   preds/audio_adapt/test_speed.npz (fine-tuned test audio, v4k) is NOT used by any step below (v4e..v4j all use audio_speed/*).
EXACT_CSV=${EXACT_CSV:-$ASSETS/exact_footage_638.csv} # 638 test rows with their copied labels, md5 9130428585eb97f3c71547476c74727a (cols clip_id,track,score,fraction_start,fraction_end,x1..y6)
OVERLAP_DETECT=${OVERLAP_DETECT:-$ASSETS/overlap_detect.csv}  # preds/end_stack/overlap_detect.csv md5 f668ea9f387de9d97a6e5bd1eb422abe; 7,108 seen test rows, cols clip_id,track,score,best; list = score >= 0.995
V4J_CSV=${V4J_CSV:-$ASSETS/sub_v4j_unseenstack.csv}   # output/sub/sub_v4j_unseenstack.csv md5 7ad1ba6f75976133f1d8a33df3869c01: source of the 3,332 unseen-circuit rows (kept as they are)

# ------------------------------------------------------------------------------------------------ A1-DEPENDENT inputs (YOU swap these)
# All three: the A1 flavour must be the same one for every step below (frame_align uses the same three files as path_audio).
#  A1_OOF  csv, one row per train clip with fold >= 0 (13,066 rows; the clip's A1 prediction made WITHOUT that clip's fold; fold = repo/splits/folds.csv fold).
#          columns: clip_id, fold, track, fraction_start, fraction_end, x1,y1,x2,y2,...,x6,y6   (extra columns are ignored)
#          original: bundle/a1_oof_predictions_v2.csv md5 f6d6b8ce579a485d1768b7cab341cce5 (Viterbi REFINE=0 rows)
#  A1_HO   parquet indexed by clip_id, the 2,174 holdout clips (splits/folds.csv fold == -1), predicted by an A1 that never saw them.
#          columns: track, fraction_start, fraction_end, x1..y6 AND f25,f35,f45,f55,f65,f75 (track fraction of each of the six path
#          points, unwrapped near fraction_start). Only holdout mode reads f25..f75 (it does not re-project x/y); if you have no
#          per-point fractions you can fill them with analysis/path_audio.py proj() of (x_k, y_k) (not bit-identical to the original).
#          original: bundle/v3_bundle/a1_v3_refine2/holdout.parquet md5 4b7b3044803859391ea02ee724a5e914 (REFINE=2 rows)
#  A1_TEST csv, all 10,440 test clips, same column order as sample_submission: clip_id, track, fraction_start, fraction_end, x1,y1..x6,y6.
#          Only rows on the 20 seen circuits are read/changed; rows of 2025_dutch / 2025_miami / 2025_são_paulo pass through
#          untouched (they may hold anything, e.g. the v4j unseen rows) and are replaced at the end by v4j's.
#          Every clip_id must exist in test_speed.npz (split 1). Clip -> circuit assignment (track) must agree with v4j's
#          for the 638 exact-footage and 3,332 unseen clips, else `assemble` stops.
#          original: preds/sub/sub_v4c_drive_refine.csv md5 74f0efb861b3670ec05db8e2d6265fcd (v3 seen rows = A1 REFINE=2 + overlap train-label copy;
#                    its unseen rows came from drive_match REFINE=1 R_SD=15, job in docs/trackB_log.md; irrelevant here).
A1_OOF=${A1_OOF:-}
A1_HO=${A1_HO:-}
A1_TEST=${A1_TEST:-}
need_a1() { for v in A1_OOF A1_HO A1_TEST; do [ -n "${!v}" ] && [ -f "${!v}" ] || { echo "set $v to an existing file (see the A1-DEPENDENT block at the top)"; exit 1; }; done; }

# ------------------------------------------------------------------------------------------------ derived paths
V4E_OOF_ROWS=$OUT/oof_rows_v4e.csv
V4E_HO_ROWS=$OUT/ho_rows_v4e.csv
V4E_SUB=$OUT/sub_v4e_pathaudio_ends.csv
STACK_OUT=$OUT/sub_v4h2_3align.csv
V4J_OUT=${V4J_OUT:-$OUT/sub_v4j_rebuilt.csv}
ALIGN_DIRS=$ALIGN_ROOT/align_seg2full:$ALIGN_ROOT/align_seg1full:$ALIGN_ROOT/align_seg4full   # ORDER MATTERS: seg2 -> feature prefix al_, seg1 -> al1_, seg4 -> al2_
mkdir -p "$OUT"

expect() {  # expect <file> <md5 of the original run> [soft]   (soft: report only, never fail)
  local m; m=$(md5sum "$1" | cut -d' ' -f1)
  if [ "$EXPECT_ORIG" = 1 ]; then
    [ "$m" = "$2" ] && echo "  md5 OK $m  $(basename "$1")" || { echo "  md5 DIFFERS $m (original $2)  $(basename "$1")"; [ "${3:-}" = soft ] || return 1; }
  else
    echo "  md5 $m  $(basename "$1")   (original run, original A1: $2)"
  fi
}

step_check() {
  [ -f "$REPO/analysis/path_audio.py" ] && [ -f "$REPO/splits/folds.csv" ] || { echo "REPO=$REPO is not the project checkout"; exit 1; }
  # path_audio.py holdout reads <DATA>/../repo/splits/folds.csv: data/ and repo/ must be siblings (symlink if they are not)
  [ -f "$(dirname "$DATA")/repo/splits/folds.csv" ] || { echo "need $(dirname "$DATA")/repo -> $REPO (symlink)"; exit 1; }
  need_a1
  for f in "$DATA/train.csv" "$DATA/train_telemetry.csv" "$DATA/sample_submission.csv" "$SPEED_FOLDS" "$SPEED_TEST"; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
  done
  [ -d "$DATA/tracks" ] || { echo "missing $DATA/tracks"; exit 1; }
  echo "layout ok"
}

# ================================================================================================ v4e: path_audio.py
# Env as run: FSFE=1 WF=0.5 W=0.7 (WE default 1.0; MAXDEV default 0.15; RATE must be unset = off; HEAD added RATE=1 later, not used for v4e).
# `env -u` guards against stale variables in your shell. Jobs only need ~2 CPU / 4 GB.

# 1. OOF fold check, also writes the OOF rows the stacker trains on (+ fold column).
#    Original: sbatch job 25311127 (-c 16 --mem 64G, the &&-chain also ran end_stack.py without ALIGN: not needed);
#    same command w/o ROWS_OUT: job 25305412 (-c 2 --mem 24G, 2:19). Re-run here: 1:40 (HEAD), 2 CPU, 1.4 GB RSS.
#    Expect stdout: "OOF W=0.7 MAXDEV=0.15: reshaped 13061/13066; seen track-weighted 0.9226 -> 0.9309 (+0.0083); s_path 0.9184 -> 0.9336;
#                    CI95 [+0.0080,+0.0087]" (original A1). Output md5 a3990e57ac17b25e3cf0c4ec3ef3da76 (13,066 rows).
#    argv: oof <data> <a1 oof csv> <speed_folds.npz> <folds.csv>
step_v4e_oof() {
  need_a1
  (cd "$REPO" && env -u RATE -u MAXDEV -u WE -u SAVE FSFE=1 WF=0.5 W=0.7 ROWS_OUT="$V4E_OOF_ROWS" \
     "$PY" -u -I analysis/path_audio.py oof "$DATA" "$A1_OOF" "$SPEED_FOLDS" "$REPO/splits/folds.csv")
  expect "$V4E_OOF_ROWS" a3990e57ac17b25e3cf0c4ec3ef3da76
}

# 2. Holdout check + holdout rows. Chained after the OOF command in job 25311127 (earlier gate runs: jobs 25305534 ...).
#    Holdout audio speed = split==0 clips of test_speed.npz. Re-run: 0:27 (HEAD) / 1:15 (be95fea), 2 CPU.
#    Expect stdout: "holdout W=0.7: reshaped 2170/2174; score 0.9217 -> 0.9274 (+0.0057); s_path 0.9152 -> 0.9294; CI90 [+0.0044,+0.0068]".
#    Output md5 b578d56a192d54b61e346c524d6a8fdf (2,174 rows). argv: holdout <data> <holdout.parquet> <test_speed.npz>
step_v4e_holdout() {
  need_a1
  (cd "$REPO" && env -u RATE -u MAXDEV -u WE -u SAVE FSFE=1 WF=0.5 W=0.7 ROWS_OUT="$V4E_HO_ROWS" \
     "$PY" -u -I analysis/path_audio.py holdout "$DATA" "$A1_HO" "$SPEED_TEST")
  expect "$V4E_HO_ROWS" b578d56a192d54b61e346c524d6a8fdf
}

# 3. Test build = sub_v4e_pathaudio_ends.csv (job 25305641: -c 2 --mem 16G, 1:29; re-run 0:39 HEAD). WE=1 was set explicitly here (= default).
#    Expect stdout: "build W=0.7 MAXDEV=0.15: reshaped 7068 rows of 10440; dev median 0.006 p90 0.026" (original A1).
#    Output md5 67aa51614dc7d60449978906781f7f7b (= output/sub/sub_v4e_pathaudio_ends.csv). 40 of 7,108 seen rows stay at A1 (MAXDEV check).
#    The 638 exact-footage rows ARE moved here (median ~1 m); they are put back at the very end (assemble).
#    argv: build <data> <sub.csv> <test_speed.npz> <out.csv> [seen|all]   ("seen" = skip rows of the 3 unseen circuits)
step_v4e_build() {
  need_a1
  (cd "$REPO" && env -u RATE -u MAXDEV -u SAVE -u ROWS_OUT W=0.7 FSFE=1 WF=0.5 WE=1 \
     "$PY" -u -I analysis/path_audio.py build "$DATA" "$A1_TEST" "$SPEED_TEST" "$V4E_SUB" seen)
  expect "$V4E_SUB" 67aa51614dc7d60449978906781f7f7b
}

# ================================================================================================ thumbnails (fixed, A1-independent)
# 25,680 clips (15,240 train from data/train/*.mp4 + 10,440 test from data/validation/*.mp4), uint8 (n_frames, 2304) = 96x24 gray of the
# top 46 % band, 50 fps, 24 GB. Skips existing files. Original: Torch job 25308597, 16 tasks x (16 cpu, 24G), 4:39-8:02 min per task.
#   sbatch --parsable -A <acct> -p <partition> -c 16 --mem 24G -t 1:30:00 --array=0-15 -J f1b_thumbs \
#     --export=ALL,ROOT=$ROOT,REPO=$REPO,DATA=$DATA,PY=$PY,THUMBS=$THUMBS,STEPS=thumbs_shard --wrap "bash $PWD/rebuild_v4e_v4j.sh"
#   (original wrapper: repo/hpc/f1b_thumbs.sbatch)
step_thumbs_shard() {   # one array task = one shard k of 16
  (cd "$REPO" && "$PY" -u -I src/thumbs.py "$DATA" "$THUMBS" "${SHARD:-${SLURM_ARRAY_TASK_ID:?array task id or SHARD}}" "${THUMB_SHARDS:-16}" "${SLURM_CPUS_PER_TASK:-16}")
}

# ================================================================================================ frame_align.py x3  (A1: start/end guess)
# Per query clip it searches dl in +-30 m and a scale 0.96..1.04 around the A1 start (and end), on windows of SEG seconds at the start and at the end,
# against every other lap's frames; writes fs_k{K}, fe_k{K}, pk_k{K}, pke_k{K} (K = 1,3,5,10,20), aff1, affmed, n_laps per (clip, role).
# Queries per track: oof (from A1_OOF, fold>=0), ho (A1_HO), test (A1_TEST rows of that track). Database: other laps' train frames
# (OOF queries skip their own lap and all holdout laps; ho skips holdout laps; test uses all). One task = (track, chunk of 3): 20 x 3 = 60 tasks.
# The three runs: SEG=2, SEG=1, SEG=4, all with QSTEP=2 (QPTS unset = off). They need a NEW run for a new A1: fs_a1/fe_a1 are baked in.
#   Torch jobs: 25311397 (SEG=2, 8.2 task-h), 25314157 (SEG=1, 5.9 task-h), 25314171 (SEG=4, 11.6 task-h); 16 cpu / 40 GB per task,
#   2 to 60 min per task (slowest: las_vegas, qatar, united_states chunks); outputs 60 csv each, 22,348 rows (13,066 oof + 2,174 ho + 7,108 test).
#   Original submission (sacct SubmitLine):
#     sbatch --parsable -A torch_pr_60_general -p cs --export=ALL,SEG=2,QSTEP=2,OUT=/scratch/pa2753/f1/preds/align_seg2full repo/hpc/f1b_align.sbatch
#     (same with SEG=1 -> align_seg1full and SEG=4 -> align_seg4full; sbatch directives inside: -c 16 --mem=40G -t 3:00:00 --array=0-59)
#   On burst (adapt -A/-p), one array per SEG:
#     for SG in 2 1 4; do sbatch --parsable -A <acct> -p <partition> -c 16 --mem 40G -t 3:00:00 --array=0-59 -J f1b_align_seg$SG \
#         --export=ALL,ROOT=$ROOT,REPO=$REPO,DATA=$DATA,PY=$PY,THUMBS=$THUMBS,OUT=$OUT,ALIGN_ROOT=$ALIGN_ROOT,SPEED_FOLDS=$SPEED_FOLDS,SPEED_TEST=$SPEED_TEST,A1_OOF=$A1_OOF,A1_HO=$A1_HO,A1_TEST=$A1_TEST,STEPS=align_task,SEG=$SG \
#         --wrap "bash $PWD/rebuild_v4e_v4j.sh"; done
SEEN_TRACKS=(2025_abu_dhabi 2025_australian 2025_austrian 2025_azerbaijan 2025_bahrain 2025_belgian 2025_british 2025_canadian
             2025_chinese 2025_emilia-romagna 2025_hungarian 2025_italian 2025_japanese 2025_las_vegas 2025_mexico_city 2025_monaco
             2025_qatar 2025_singapore 2025_spanish 2025_united_states)
step_align_task() {   # needs SEG (2|1|4) and SLURM_ARRAY_TASK_ID (or TASK) in 0..59
  local sg=${SEG:?set SEG=2, 1 or 4} id=${TASK:-${SLURM_ARRAY_TASK_ID:?array task id or TASK}}
  local nt=${SLURM_CPUS_PER_TASK:-16}
  need_a1
  # frame_align.py reads the A1 inputs from these env vars (its defaults point at /scratch/pa2753/f1/..., which is why they are set explicitly)
  (cd "$REPO" && env -u QPTS -u SHAPE \
     OMP_NUM_THREADS=$nt OPENBLAS_NUM_THREADS=$nt MKL_NUM_THREADS=$nt \
     SEG="$sg" QSTEP=2 OOF_CSV="$A1_OOF" HO_PARQUET="$A1_HO" TEST_CSV="$A1_TEST" SPEED_OOF="$SPEED_FOLDS" SPEED_TEST="$SPEED_TEST" \
     "$PY" -u -I src/frame_align.py "$DATA" "$THUMBS" "$ALIGN_ROOT/align_seg${sg}full" "${SEEN_TRACKS[$((id / 3))]}" "$((id % 3))" 3)
}
# Original output concatenation md5 (sorted files, original A1): seg2 381e4c75f326e39ef5ff3790d7981188, seg1 3673e5860037c2cc1e5f833cc8de3c7f,
# seg4 887e098dfd32e2235cfb9d1fac7e0e83. Task 8 (austrian chunk 2, SEG=2, 2 min) was re-run here and matched the original file.

# ================================================================================================ v4h: residual end stacker
# HistGradientBoosting (absolute error, random_state 0: deterministic; the Torch re-run was byte-identical), trained on all OOF rows for holdout/test;
# features: audio shape at the ends, median speed profile (built WITHOUT holdout laps), alignment deltas of the three align runs, etc.
# Moves ends AND the six path points of all seen test rows. Original job 25320269: -c 16 --mem 96G -t 3:00:00, 6:13 min (re-run 4:48).
# Env exactly as run; ALIGN_KS (default 1:3:5:10:20), NOISE_TR, NOISE (default 0:0) must stay unset.
# Expect log: "OOF ends+path a=1.0 0.9382 (+0.0074, CI [+0.0068,+0.0080])", "holdout ends+path 0.9352 (+0.0078, CI [+0.0066,+0.0092])",
#             "test: moved 7108 seen rows, start shift median 2.32 m p90 6.51 m; wrote ..." (original A1).
# Output md5 61607b4cdd2e3136bb580ab6cc2a1cfa (original name preds/end_stack/sub_v4h2_3align.csv; NOT sub_v4h_3align.csv md5 e9056086
# (earlier, holdout laps inside the median profile) and NOT sub_v4i_4align.csv). With the v4e build as test rows the file md5 is 603bf97fad4b...,
# because only the unseen rows differ (v4c's instead of v4f's); the 7,108 seen rows are bit-identical (checked).
#   sbatch -A <acct> -p <partition> -c 16 --mem 96G -t 3:00:00 -J f1b_endstack --export=ALL,STEPS=end_stack,<same vars as above> --wrap "bash $PWD/rebuild_v4e_v4j.sh"
# argv: <data> <oof_rows> <speed_folds> <ho_rows> <test_speed> <test_rows csv> <out csv>.  The original 6th argument was
# preds/sub/sub_v4f_unseen_pseudo.csv (md5 9921eae81cf39ed19c1fea23210b70c5), whose 7,108 seen rows equal v4e's (v4f = v4e + pseudo-label unseen rows);
# here the default is the v4e build output (STACK_TEST_ROWS to override). The stacker only moves seen rows and predicts row by row, so the SEEN rows
# are identical either way; the whole-file md5 61607b4c... needs the v4f file as test rows, because the unseen rows differ (they are replaced in `assemble`).
step_end_stack() {
  for d in ${ALIGN_DIRS//:/ }; do
    [ "$(ls "$d"/align_*.csv 2>/dev/null | wc -l)" = 60 ] || { echo "$d must hold 60 align_*.csv (22,348 rows in total)"; exit 1; }
  done
  (cd "$REPO" && env -u NOISE_TR -u NOISE -u ALIGN_KS -u RATE \
     OMP_NUM_THREADS=16 ITER=600 LR=0.03 LEAF=63 AUD=0 FIT=1 PATH_STACK=1 BEST_A=1.0 ALIGN="$ALIGN_DIRS" A=1.0 \
     "$PY" -u -I analysis/end_stack.py "$DATA" "$V4E_OOF_ROWS" "$SPEED_FOLDS" "$V4E_HO_ROWS" "$SPEED_TEST" "${STACK_TEST_ROWS:-$V4E_SUB}" "$STACK_OUT")
  expect "$STACK_OUT" 61607b4cdd2e3136bb580ab6cc2a1cfa soft
}

# ================================================================================================ v4j assembly
# How the real v4j was made (all three on Torch, seconds each; outputs verified byte for byte):
#   a) work/f1b_build.py     sub_v4h2_3align.csv -> sub_v4h_endstack3.csv  md5 3fb9b6122b7756b73ffa6c8cf7d23a56 (= v4h):
#        sets the 638 rows (overlap_detect.csv score >= 0.995) back to their sub_v4c_drive_refine.csv values, %.6f
#   b) analysis/build_sub_seen_unseen.py (= work/f1b_build2.py, commit d570d19)
#        sub_v4h2_3align.csv + preds/drive_pr_ts/drive_test.csv -> sub_v4h_ts.csv md5 2831ab91c02305bd43b5d83fa5e1e280 (638 rows kept, unseen rows from the
#        TEST_SCALE=0.978 drive run, job 25324988)
#   c) work/build_unseen_sub.py  sub_v4h_ts.csv + preds/unseen_stack/unseen_v1.csv -> sub_v4j_unseenstack.csv md5 7ad1ba6f75976133f1d8a33df3869c01
#        (unseen rows overwritten, default float repr, so unseen rows are full precision and the seen rows 6 decimals)
# a) to c) are folded into the single python below, which takes the seen rows from YOUR stacker output, the 638 labels from EXACT_CSV and the
# 3,332 unseen rows (tracks not in train.csv) from the released v4j. With the ORIGINAL stacker output it gives md5 7ad1ba6f... (verified).
# The 638 exact-footage labels are the v3 / v4c values (identical in v3, v4a, v4c, v4h, v4j, max |diff| 0.0); do not re-detect: the 0.995 threshold is razor thin
# (lowest kept score 0.995007, highest rejected 0.994983).
# 5 rows (end < start) in v4j (8 in v4h) are legitimate lap-seam crossings at this stage (later handled by analysis/seam_fix.py in v4l); the validator warns, it is not an error.
# overlap_detect.csv itself (the 638 = score >= 0.995; NOT needed for the rebuild, the list is frozen in EXACT_CSV) was made on thumbnails by
#   (Torch job 25313883, -c 16 --mem 64G, 7:03; re-run byte-identical, 7:14, 31 GB RSS):
#   cd $REPO && OMP_NUM_THREADS=16 $PY -u -I src/overlap_detect.py $DATA $THUMBS preds/sub/sub_v4c_drive_refine.csv $OUT/overlap_detect.csv
#   (3rd arg: only clip_id and track of the test rows are read; log ends "test rows with score >= 0.995: 638 of 7108")
step_derive_exact() {   # optional: how exact_footage_638.csv was made from v4j + overlap_detect.csv (md5 9130428585eb97f3c71547476c74727a)
  "$PY" -I - "$V4J_CSV" "$OVERLAP_DETECT" "$OUT/exact_footage_638_derived.csv" <<'PYEOF'
import sys
import pandas as pd
j, d, out = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]), sys.argv[3]
ov = d[d.score >= 0.995]
assert len(ov) == 638 and ov.clip_id.is_unique
cols = ["clip_id", "track", "score", "fraction_start", "fraction_end"] + [f"{a}{k}" for k in range(1, 7) for a in "xy"]
x = j.merge(ov[["clip_id", "score"]], on="clip_id")[cols]
assert len(x) == 638
x.to_csv(out, index=False)
print("wrote", out, len(x))
PYEOF
  expect "$OUT/exact_footage_638_derived.csv" 9130428585eb97f3c71547476c74727a
}

step_assemble() {   # new seen rows (stacker output) + 638 exact-footage rows + v4j unseen rows -> v4j-style submission
  "$PY" -I - "$STACK_OUT" "$EXACT_CSV" "$V4J_CSV" "$DATA/train.csv" "$DATA/sample_submission.csv" "$V4J_OUT" "$REPO/src" <<'PYEOF'
import io, sys
import pandas as pd
new_seen, exact_csv, v4j_csv, train_csv, sample_csv, out, src = sys.argv[1:8]
sys.path.insert(0, src)
from submission import validate
VAL = ["fraction_start", "fraction_end"] + [f"{a}{k}" for k in range(1, 7) for a in "xy"]
HEAD = ["clip_id", "track"] + VAL
g = pd.read_csv(new_seen)
j = pd.read_csv(v4j_csv)
assert list(g.columns) == HEAD, list(g.columns)
assert list(j.columns) == HEAD, list(j.columns)
e = pd.read_csv(exact_csv).set_index("clip_id")
seen_tracks = set(pd.read_csv(train_csv).track)
u = j[~j.track.isin(seen_tracks)].set_index("clip_id")      # unseen circuits: dutch, miami, sao paulo
g = g.set_index("clip_id")
assert len(e) == 638 and len(u) == 3332
assert set(e.index) <= set(g.index) and set(u.index) <= set(g.index) and not (set(e.index) & set(u.index))
assert (g.loc[e.index, "track"] == e.track).all(), "an exact-footage clip has another track in the new base"
assert (g.loc[u.index, "track"] == u.track).all(), "an unseen-circuit clip has another track in the new base (new A1 changed the circuit assignment)"
g.loc[e.index, VAL] = e[VAL]                                  # 638 exact-footage rows back at their copied labels
# seen rows go through %.6f like the original pipeline (f1b_build.py / f1b_build2.py wrote float_format="%.6f")
seen = g.loc[g.index.difference(u.index)]
seen = pd.read_csv(io.StringIO(seen.reset_index().to_csv(index=False, float_format="%.6f"))).set_index("clip_id")
g.loc[seen.index, VAL] = seen[VAL]
g.loc[u.index, VAL] = u[VAL]                                  # unseen rows verbatim (full precision), like build_unseen_sub.py
g = g.reset_index()
assert not g.isna().any().any()
assert g.fraction_start.between(0, 1).all() and g.fraction_end.between(0, 1).all()
s = pd.read_csv(sample_csv)
assert (g.clip_id.to_numpy() == s.clip_id.to_numpy()).all(), "row order / ids differ from sample_submission"
g.to_csv(out, index=False)
errs = validate(pd.read_csv(out), s)
print("validator:", errs if errs else "OK")
print("wrote", out, g.shape, "| exact-footage rows", len(e), "| unseen rows", len(u), "| seen rows from the new stacker", len(g) - len(e) - len(u))
PYEOF
  expect "$V4J_OUT" 7ad1ba6f75976133f1d8a33df3869c01
}

# ================================================================================================ run
STEPS=${STEPS:-"check v4e_oof v4e_holdout v4e_build end_stack assemble"}
for s in $STEPS; do
  echo "=== $s ($(date '+%F %T'))"
  "step_$s"
done
echo "done: $STEPS"
