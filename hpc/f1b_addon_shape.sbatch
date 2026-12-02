#!/bin/bash
#SBATCH -J f1b_shape
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/pa2753/f1/work/addons/logs/shape_%x_%j.out
# Telemetry path shape (analysis/path_shape_tel.py APPLY mode) as post-processing of the stacker's final path points.
# usage (race): bash repo_b/hpc/race_submit.sh cpu repo_b/hpc/f1b_addon_shape.sbatch <arm> [w=1.0] [kinds="oof ho"]
#   reads work/addons/<arm>/{oof.csv,ho.csv,stack.csv}; writes <arm>/{oof,ho}_shape_w<w>.csv and <arm>/stack_shape_w<w>.csv (kind test)
#   then (kinds oof/ho) prints the paired eval of the shaped rows against work/addons/base (analysis/addon_eval.py)
set -euo pipefail
R=/scratch/pa2753/f1; A=$R/work/addons; PY=$R/env/bin/python; REPO=$R/repo_b
ARM=${1:?arm}; WW=${2:-1.0}; KINDS=${3:-"oof ho"}
cd $REPO
for k in $KINDS; do
  case $k in oof) IN=$A/$ARM/oof.csv; OUT=$A/$ARM/oof_shape_w$WW.csv;; ho) IN=$A/$ARM/ho.csv; OUT=$A/$ARM/ho_shape_w$WW.csv;; test) IN=$A/$ARM/stack.csv; OUT=$A/$ARM/stack_shape_w$WW.csv;; esac
  echo "=== apply $k ($ARM, w=$WW) $(date '+%T')"
  env -u RATE OMP_NUM_THREADS=1 THREADS=16 APPLY_IN=$IN APPLY_OUT=$OUT APPLY_W=$WW APPLY_KIND=$k $PY -u -I analysis/path_shape_tel.py $R/data -
done
for k in $KINDS; do
  [ $k = test ] && continue
  case $k in oof) S=oof; X=oof;; ho) S=ho; X=ho;; esac
  echo "=== eval $k"
  $PY -u -I analysis/addon_eval.py $R/data $S $A/eval base=$A/base/$X.csv ${ARM}_noshape=$A/$ARM/$X.csv ${ARM}_shape_w$WW=$A/$ARM/${X}_shape_w$WW.csv
done
