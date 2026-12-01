#!/bin/bash
#SBATCH -J audio_loco_sim
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -t 1:00:00
#SBATCH -o /scratch/pa2753/f1/logs/audio_loco_sim_%j.out
# Leave-circuits-out audio speed for the two simulation triples only (LOCO groups 0-1) -> speed_loco.npz,
# consumed by analysis/sim_audio.py. Submit: hpc/race_submit.sh gpu hpc/audio_loco_sim.sbatch
R=/scratch/pa2753/f1
cd $R/repo
mkdir -p ${OUT:=$R/preds/audio_speed}
export LOCO_N=2
 $R/env/bin/python -u -I src/audio_speed.py $R/data $R/work/audio splits/folds.csv $OUT loco
