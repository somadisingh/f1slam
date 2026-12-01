#!/bin/bash
#SBATCH --job-name=f1pe
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/ss20288/f1/logs/pe_embed_%j.out
# PE-core embeddings for all clips (src/pe_embed.py work queue: every copy helps, none duplicates a part).
# Submit under all three accounts and on both A100 partitions; START spreads the copies over the part list.
#   1xA100: sbatch -A <acct> -p c12m85-a100-1 --gres=gpu:1 --cpus-per-task=12 --mem=80G --export=ALL,START=<k> ...
set -euo pipefail
R=/scratch/ss20288/f1
export HF_HOME=$R/.hf TORCH_HOME=$R/.torch HF_HUB_OFFLINE=1
cd $R
NG=$(nvidia-smi -L | wc -l); NW=$(( SLURM_CPUS_PER_TASK / NG - 1 ))
pids=()
for g in $(seq 0 $((NG - 1))); do
  CUDA_VISIBLE_DEVICES=$g env/bin/python -u -I src/pe_embed.py $R/data $R/work/pe_core $NW $(( ${START:-0} + 23 * g )) \
    > $R/logs/pe_embed_${SLURM_JOB_ID}_$g.out 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
tail -n 2 $R/logs/pe_embed_${SLURM_JOB_ID}_*.out
exit $rc
