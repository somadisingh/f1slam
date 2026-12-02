#!/bin/bash
#SBATCH --job-name=f1asplit
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=00:45:00
#SBATCH --array=0-11
#SBATCH --output=/scratch/ss20288/f1/logs/asplit_%A_%a.out
# Burst reclaims nodes about every hour (all running jobs CANCELLED by root, not requeued), so a 40-min frame_align
# task can fail forever (A100 nodes run ~8 s/clip, so even 4 parts took > 30 min). This reruns every unfinished align
# task (lock without `done`) as NS=12 parts: part s = src/frame_align.py chunk (k + 3 s) of 3 NS, i.e. sorted(Q)[k::3]
# split NS ways; the last part to finish
# merges them (rows sorted by clip_id = frame_align's own query order) into align_<track>_<k>.csv and marks the task done.
# Submitted once per account and on both A100 partitions; each part is run by the first copy that takes its lock.
#   for a in cs_gy_6643-2026fa cs_gy_6923-2026fa cs_gy_9223_int3-2026fa; do
#     env -u SLURM_GET_USER_ENV sbatch -A $a --export=ALL,TAG=mlpe hpc/align_split_burst.sbatch
#     env -u SLURM_GET_USER_ENV sbatch -A $a -p n2c48m24 --gres=none --cpus-per-task=16 --mem=20G --export=ALL,TAG=mlpe hpc/align_split_burst.sbatch
#     env -u SLURM_GET_USER_ENV sbatch -A $a -p c24m170-a100-2 --gres=gpu:2 --cpus-per-task=16 --mem=160G --export=ALL,TAG=mlpe hpc/align_split_burst.sbatch; done
set -euo pipefail
R=/scratch/ss20288/f1
TAG=${TAG:-mlpe}
NS=${NS:-12}
s=$SLURM_ARRAY_TASK_ID
AR=$R/rebuild/$TAG/align
L=$AR/.locks
SEEN_TRACKS=(2025_abu_dhabi 2025_australian 2025_austrian 2025_azerbaijan 2025_bahrain 2025_belgian 2025_british 2025_canadian
             2025_chinese 2025_emilia-romagna 2025_hungarian 2025_italian 2025_japanese 2025_las_vegas 2025_mexico_city 2025_monaco
             2025_qatar 2025_singapore 2025_spanish 2025_united_states)
I=$R/rebuild/inputs_$TAG
nt=$SLURM_CPUS_PER_TASK
take() {  # mkdir lock with takeover of a holder that left the queue; returns 1 if someone else holds it
  local d=$1
  if mkdir $d 2>/dev/null; then echo $SLURM_JOB_ID > $d/job; return 0; fi
  [ -f $d/done ] && return 1
  local h; h=$(cat $d/job 2>/dev/null || true)
  [ "$h" = "$SLURM_JOB_ID" ] && return 0
  if [ -n "$h" ] && squeue -h -j "$h" 2>/dev/null | grep -q .; then return 1; fi
  mkdir $d/takeover_$h 2>/dev/null || return 1
  echo $SLURM_JOB_ID > $d/job; return 0
}
for d in $L/seg*; do
  [ -f $d/done ] && continue
  n=$(basename $d); SEG=${n#seg}; SEG=${SEG%_*}; TASK=${n##*_}
  T=${SEEN_TRACKS[$((TASK / 3))]}; k=$((TASK % 3)); ck=$((k + 3 * s))
  [ $s -lt $NS ] || continue
  P=$AR/parts$NS/seg${SEG}_$TASK; mkdir -p $P
  if [ ! -f $P/align_${T}_$ck.csv ] && take $P/.lock_$s; then
    echo "seg $SEG task $TASK ($T chunk $k) part $s: frame_align chunk $ck/$((3 * NS)) ($(date '+%T'))"
    (cd $R/repo && env -u QPTS -u SHAPE OMP_NUM_THREADS=$nt OPENBLAS_NUM_THREADS=$nt MKL_NUM_THREADS=$nt \
       SEG=$SEG QSTEP=2 OOF_CSV=$I/a1_oof.csv HO_PARQUET=$I/a1_holdout.parquet TEST_CSV=$I/a1_test.csv \
       SPEED_OOF=$R/release_assets/speed_folds.npz SPEED_TEST=$R/release_assets/test_speed.npz \
       $R/env/bin/python -u -I src/frame_align.py $R/data $R/work/thumbs_u8 $P $T $ck $((3 * NS)))
    touch $P/.lock_$s/done
  fi
  # merge once all parts exist
  if [ "$(ls $P/align_${T}_*.csv 2>/dev/null | wc -l)" = $NS ] && mkdir $P/.merge 2>/dev/null; then
    $R/env/bin/python -I - $P $T $k $NS $AR/align_seg${SEG}full/align_${T}_$k.csv <<'PYEOF'
import sys
from pathlib import Path
P, T, k, ns, out = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
head, rows = None, []
for s in range(ns):
    lines = (P / f"align_{T}_{k + 3 * s}.csv").read_text().splitlines()
    assert head is None or lines[0] == head
    head = lines[0]
    rows += lines[1:]
rows.sort(key=lambda r: r.split(",", 1)[0])
assert len(set(r.split(",", 1)[0] for r in rows)) == len(rows)
Path(out + ".tmp").write_text("\n".join([head] + rows) + "\n")
Path(out + ".tmp").rename(out)
print(f"merged {len(rows)} rows -> {out}")
PYEOF
    touch $d/done
  fi
done
echo "part $s finished ($(date '+%T'))"
