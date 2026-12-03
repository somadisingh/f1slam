#!/bin/bash
#SBATCH -J f1x_ft
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH -t 8:00:00
#SBATCH -o /scratch/pa2753/f1/work/ftdesc/logs/ft_%j.out
# Burst copy of hpc/ftdesc.sbatch (Torch GPU queues were ~1.5 days out). Frames relayed from Torch as q80 JPEG,
# holdout clips carry only their 6 path frames. Usage: sbatch hpc/ftdesc_burst.sbatch <tag> <steps> [excl] [rows] [kind]
R=/scratch/pa2753/f1
cd $R/repo
export HF_HOME=$R/hf OMP_NUM_THREADS=4 NW=10
export STEPS=${2:-3000} EXCL=${3:--1}
TAG=$1
ROWS=${4:-$R/work/addons/base/ho.csv}
KIND=${5:-ho}
PY=/scratch/pa2753/envs/geo/bin/python
mkdir -p $R/work/ftdesc/$TAG
nvidia-smi -L
set -e
[ -f $R/work/ftdesc/$TAG/model.pt ] || $PY -u src/ftdesc.py train $TAG
[ -f $R/work/ftdesc/$TAG/emb_train.npz ] || $PY -u src/ftdesc.py embed $TAG train
$PY -u src/ftdesc.py loc $TAG $ROWS $KIND $R/work/ftdesc/$TAG/loc_$KIND.csv
