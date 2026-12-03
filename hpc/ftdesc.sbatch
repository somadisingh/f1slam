#!/bin/bash
#SBATCH -J f1x_ft
#SBATCH -c 16
#SBATCH --mem=110G
#SBATCH --gres=gpu:1
#SBATCH -t 4:00:00
#SBATCH -o /scratch/pa2753/f1/work/ftdesc/logs/ft_%j.out
# Fine-tuned frame descriptor pilot (trackB_log section 31): train -> embed train frames -> localise holdout path frames.
# Usage: race_submit.sh gpu hpc/ftdesc.sbatch <tag> <steps> [excl_folds] [rows.csv] [kind]
#   steps 0 = zero-shot DINOv2 (CLS+mean) baseline; excl default -1 (holdout laps); rows default v5m-base holdout rows (work/addons/base/ho.csv).
R=/scratch/pa2753/f1
cd $R/repo
export HF_HOME=$R/hf OMP_NUM_THREADS=4 NW=14
export STEPS=${2:-3000} EXCL=${3:--1}
TAG=$1
ROWS=${4:-$R/work/addons/base/ho.csv}
KIND=${5:-ho}
PY=$R/env/bin/python
mkdir -p $R/work/ftdesc/$TAG
nvidia-smi -L
set -e
[ -f $R/work/ftdesc/$TAG/model.pt ] || $PY -u src/ftdesc.py train $TAG
[ -f $R/work/ftdesc/$TAG/emb_train.npz ] || $PY -u src/ftdesc.py embed $TAG train
$PY -u src/ftdesc.py loc $TAG $ROWS $KIND $R/work/ftdesc/$TAG/loc_$KIND.csv
