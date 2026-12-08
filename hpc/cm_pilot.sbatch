#!/bin/bash
#SBATCH --job-name=f1cm
#SBATCH -A cs_gy_6643-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=00:28:00
#SBATCH --output=/scratch/ss20288/f1/logs/cm_pilot_%j.out
# PLAN 14.2 C1: CliqueMining descriptors on the backbone-pilot clips (src/cm_embed.py), both halves on one A100.
# Resumable (parts are skipped when present): resubmit until both logs say "done". Then src/pilot_eval.py ml+pe ml+pe+cm ...
set -euo pipefail
R=/scratch/ss20288/f1
export TORCH_HOME=$R/.torch HF_HOME=$R/.hf HF_HUB_OFFLINE=1
cd $R/repo
nvidia-smi -L
pids=()
for g in 0 1; do
  $R/env/bin/python -u -I src/cm_embed.py $R/data $R/work/pilot/clips_$g.txt $R/work/pilot/emb_cm_$g 5 \
    $R/ext/cliquemining $R/ext/cliquemining_weights.ckpt ${HUB:-$R/.torch/hub/facebookresearch_dinov2_main} \
    > $R/logs/cm_pilot_${SLURM_JOB_ID}_$g.out 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
tail -n 2 $R/logs/cm_pilot_${SLURM_JOB_ID}_*.out
exit $rc
