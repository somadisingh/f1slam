#!/bin/bash
#SBATCH -J f1b_aeval
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 0:40:00
#SBATCH -o /scratch/pa2753/f1/work/addons/logs/eval_%x_%j.out
# usage (race): race_submit.sh cpu repo_b/hpc/f1b_addon_eval.sbatch <tag> name=file ...   (files relative to work/addons; first = base)
# prints the paired eval for oof and ho; files <x> are given without the oof/ho suffix: <dir>/<stem> -> <dir>/<stem>oof.csv? no: name=<dir>/<file-pattern with @ for oof|ho>
set -euo pipefail
R=/scratch/pa2753/f1; A=$R/work/addons; PY=$R/env/bin/python
TAG=$1; shift
cd $R/repo_b
for S in oof ho; do
  ARGS=(); for kv in "$@"; do n=${kv%%=*}; f=${kv#*=}; ARGS+=("$n=$A/${f//@/$S}"); done
  echo "=== $TAG $S"
  $PY -u -I analysis/addon_eval.py $R/data $S $A/eval "${ARGS[@]}"
done
