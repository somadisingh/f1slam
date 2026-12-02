#!/bin/bash
#SBATCH -J f1x_vo
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o /scratch/pa2753/f1/logs/vo_%j.out
cd /scratch/pa2753/f1/work/vo
PYTHONPATH=/scratch/pa2753/f1/repo/src /scratch/pa2753/f1/env/bin/python -u vo_yaw.py 32 30
