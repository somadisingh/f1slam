#!/bin/bash
# CliqueMining pilot embeddings on CPU (A100 nodes failing to boot, 8 Dec): 12 tasks x ~252 clips, fp32 ~19 img/s.
#SBATCH --job-name=f1cmc
#SBATCH -A cs_gy_6643-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH --time=00:28:00
#SBATCH --array=0-11
#SBATCH --output=/scratch/ss20288/f1/logs/cm_cpu_%A_%a.out
R=/scratch/ss20288/f1
cd $R/repo
i=$SLURM_ARRAY_TASK_ID
CM_PART=40 ../env/bin/python -u -I src/cm_embed.py ../data ../work/pilot/cmsplit_$(printf %02d $i) ../work/pilot/emb_cm_c$i 4 \
  $R/ext/cliquemining $R/ext/cliquemining_weights.ckpt $R/ext/dinov2_hub
