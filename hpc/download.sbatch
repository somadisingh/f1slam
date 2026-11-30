#!/bin/bash
#SBATCH --job-name=f1dl
#SBATCH --partition=n2c48m24
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=10:00:00
#SBATCH --output=/scratch/ss20288/f1/logs/dl_%j.out
# Download the F1 onboard dataset from HF in resumable ranged parts, verify sha256 while extracting.
# Re-running is safe: finished archives are skipped (.done markers), partial parts resume.
set -uo pipefail
D=/scratch/ss20288/f1/data
DL=/scratch/ss20288/f1/dl
mkdir -p "$D" "$DL"
BASE=https://huggingface.co/datasets/pxndey/csgy6643-p5/resolve/main
NP=4

get() {  # name size sha256 tarflags
  local n=$1 size=$2 sha=$3 flags=$4
  if [ -f "$D/.$n.done" ]; then echo "$(date -u +%T) $n already done"; return 0; fi
  local ps=$(( (size + NP - 1) / NP ))
  echo "$(date -u +%T) $n: downloading $size bytes in $NP parts"
  for i in $(seq 0 $((NP - 1))); do
    (
      a=$((i * ps)); b=$(((i + 1) * ps - 1)); [ "$b" -ge "$size" ] && b=$((size - 1))
      want=$((b - a + 1)); f="$DL/$n.part$i"
      for try in $(seq 1 20); do
        have=$(stat -c %s "$f" 2>/dev/null || echo 0)
        [ "$have" -eq "$want" ] && break
        [ "$have" -gt "$want" ] && { echo "part $i too big, restarting"; rm -f "$f"; have=0; }
        curl -sSL --retry 5 --retry-delay 10 -r "$((a + have))-$b" "$BASE/$n" >> "$f" || sleep 15
      done
      echo "$(date -u +%T) $n part $i: $(stat -c %s "$f")/$want"
    ) &
  done
  wait
  local tot=0
  for i in $(seq 0 $((NP - 1))); do tot=$((tot + $(stat -c %s "$DL/$n.part$i"))); done
  if [ "$tot" -ne "$size" ]; then echo "ERROR $n size $tot != $size"; return 1; fi
  echo "$(date -u +%T) $n: extracting + hashing"
  rm -f "$DL/$n.sha"
  ( cd "$D" && cat $(for i in $(seq 0 $((NP - 1))); do echo "$DL/$n.part$i"; done) \
      | tee >(sha256sum > "$DL/$n.sha") | tar $flags - ) || { echo "ERROR tar $n"; return 1; }
  for k in $(seq 1 120); do [ -s "$DL/$n.sha" ] && break; sleep 2; done
  local got; got=$(cut -d' ' -f1 "$DL/$n.sha")
  if [ "$got" != "$sha" ]; then echo "ERROR $n sha $got != $sha (parts kept)"; return 1; fi
  echo "$(date -u +%T) $n: sha OK"
  touch "$D/.$n.done"
  rm -f "$DL/$n.part"*
}

get meta.tar.gz 127421192 f22ccd938d22d7d320e44a45610b1ec139ac4727bf44e8d8e914d5f39673db82 -xzf
get train.tar 171842782208 0326535d5f94e8ddedf520cf43b5d3e1879d3e9d9d3f624e0c7da43eddf3be72 -xf
get validation.tar 115590338048 b1eca8a135c661ce339b73db70fc545a5dffc2bf5ee3ca4966d01ef2d12b1c7c -xf
echo "$(date -u +%T) counts: train $(ls "$D/train" 2>/dev/null | wc -l) validation $(ls "$D/validation" 2>/dev/null | wc -l)"
