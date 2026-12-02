#!/bin/bash
#SBATCH -J f1b_addon
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/pa2753/f1/work/addons/logs/stack_%x_%j.out
# Add-on gate runs of the v5m stacker on the Torch v5m base (work/v5m_torch): one end_stack run (folds + holdout + test) per arm.
# usage (race): bash repo_b/hpc/race_submit.sh cpu repo_b/hpc/f1b_addon_stack.sbatch <name> [VAR=value ...]
#   outputs in work/addons/<name>/: stack.csv (test rows), stack.log, oof.csv + ho.csv (per-clip tables with final rows and scores)
#   arms: base | span2 (SPAN_MODE=2) | sift (SIFT=work/sift_ends:work/sift_ends_v5m) | dt0 (PATH_TARGET_DT=0) | combos
set -euo pipefail
R=/scratch/pa2753/f1; W=$R/work/v5m_torch; A=$R/work/addons
N=${1:?name}; shift
for kv in "$@"; do export "$kv"; done
mkdir -p $A/$N $A/logs
echo "arm $N env: $* ($(date))"
OOF_OUT=$A/$N/oof.csv HO_OUT=$A/$N/ho.csv bash $W/stack.sh $A/$N/stack.csv
