#!/bin/bash
#SBATCH --job-name=f1dl
#SBATCH --partition=cs
#SBATCH --account=torch_pr_39_general
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/pa2753/f1/logs/dl_%j.out
# Torch copy of the dataset (Track B / S3). Streams each archive curl -> sha256 -> tar, so no tarball is ever stored
# (scratch quota: ~780 GB free; extracted data ~288 GB). Train and test (validation) download in parallel.
# Not resumable mid-archive: a failed archive is re-streamed from scratch on the next run (.done markers skip finished ones).
set -uo pipefail
R=/scratch/pa2753/f1
D=$R/data
mkdir -p "$D" "$R/logs"
BASE=https://huggingface.co/datasets/pxndey/csgy6643-p5/resolve/main

get() {  # name sha256 tarflags
  local n=$1 sha=$2 flags=$3
  if [ -f "$D/.$n.done" ]; then echo "$(date -u +%T) $n already done"; return 0; fi
  for try in 1 2 3; do
    echo "$(date -u +%T) $n: streaming (try $try)"
    rm -f "$R/logs/$n.sha"
    ( cd "$D" && curl -sSfL --retry 5 --retry-delay 10 "$BASE/$n" \
        | tee >(sha256sum > "$R/logs/$n.sha") | tar $flags - ) || { echo "ERROR stream/tar $n"; continue; }
    for k in $(seq 1 300); do [ -s "$R/logs/$n.sha" ] && break; sleep 2; done
    local got; got=$(cut -d' ' -f1 "$R/logs/$n.sha")
    if [ "$got" = "$sha" ]; then echo "$(date -u +%T) $n: sha OK"; touch "$D/.$n.done"; return 0; fi
    echo "ERROR $n sha $got != $sha"
  done
  return 1
}

get meta.tar.gz f22ccd938d22d7d320e44a45610b1ec139ac4727bf44e8d8e914d5f39673db82 -xzf
get train.tar 0326535d5f94e8ddedf520cf43b5d3e1879d3e9d9d3f624e0c7da43eddf3be72 -xf &
get validation.tar b1eca8a135c661ce339b73db70fc545a5dffc2bf5ee3ca4966d01ef2d12b1c7c -xf &
while kill -0 %1 2>/dev/null || kill -0 %2 2>/dev/null; do
  sleep 300; echo "$(date -u +%T) progress: train $(ls "$D/train" 2>/dev/null | wc -l)/15240 validation $(ls "$D/validation" 2>/dev/null | wc -l)/10440 $(du -sh "$D" | cut -f1)"
done
wait
echo "$(date -u +%T) counts: train $(ls "$D/train" | wc -l) validation $(ls "$D/validation" | wc -l)"
