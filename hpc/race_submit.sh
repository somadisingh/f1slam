#!/bin/bash
# Submit one Slurm job (or array) under every Torch account; the first copy of each task to start runs,
# the others cancel themselves / get cancelled. Torch disables `sbatch --test-only`, so racing is the only
# reliable way to get the fastest start.
#   hpc/race_submit.sh cpu|gpu <script.sbatch> [script args]       (array: put #SBATCH --array in the script)
# #SBATCH lines of the script are kept except account/partition, which are set per account below.
set -euo pipefail
KIND=$1; SCRIPT=$2; shift 2
R=$(cd "$(dirname "$0")/.." && pwd)
ACCTS=(torch_pr_60_general torch_pr_60_tandon_priority torch_pr_39_general torch_pr_60_tandon_advanced torch_pr_39_tandon_advanced)
parts() {  # candidate partition lists per account, tried in order until sbatch accepts one
  if [ "$KIND" = cpu ]; then echo "cpu_short,cs,cl,cpu_prem cs,cl,cpu_short cs"; return; fi
  case $1 in
    *tandon_priority) echo "h200_tandon_prem,b200_tandon_prem,h200_tandon,h100_tandon,a100_tandon h200_tandon,h100_tandon,a100_tandon" ;;
    *tandon_advanced) echo "h200_tandon,h100_tandon,a100_tandon" ;;
    *) echo "l40s_public,h200_public" ;;
  esac
}
OPTS=()
while read -r l; do
  o=${l#\#SBATCH }
  case $o in -A*|--account*|-p\ *|-p|--partition*) ;; *) OPTS+=($o) ;; esac
done < <(grep -E '^#SBATCH ' "$SCRIPT")
RD=/scratch/$USER/f1/logs/race/$(date +%s)_$(basename "$SCRIPT" .sbatch)
mkdir -p "$RD"
for a in "${ACCTS[@]}"; do
  for p in $(parts "$a"); do
    if id=$(sbatch --parsable -A "$a" -p "$p" "${OPTS[@]}" --export=ALL,RACE_DIR="$RD" \
            "$R/hpc/race_run.sh" "$SCRIPT" "$@" 2>/dev/null); then
      echo "$id" >> "$RD/ids"; echo "$a $p $id"; break
    fi
  done
done
echo "race dir $RD"
