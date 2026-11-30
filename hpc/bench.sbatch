#!/bin/bash
#SBATCH --job-name=f1bench
#SBATCH --partition=c12m85-a100-1
#SBATCH --account=cs_gy_9223_int3-2026fa
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ss20288/f1/logs/bench_%j.out
# P0.1 decode + encoder throughput on one A100. Weights pre-fetched into $HF_HOME on a CPU node.
set -euo pipefail
R=/scratch/ss20288/f1
export HF_HOME=$R/.hf HF_HUB_OFFLINE=1
cd $R
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
env/bin/python -u -I src/bench.py $R/data
