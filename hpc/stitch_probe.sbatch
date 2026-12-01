#!/bin/bash
#SBATCH -J stitch_probe
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/pa2753/f1/logs/stitch_%j.out
# Stitching feasibility on both simulation triples (analysis/stitch_probe.py). Submit: hpc/race_submit.sh cpu hpc/stitch_probe.sbatch
R=/scratch/pa2753/f1
cd $R/repo
for tri in 2025_hungarian,2025_singapore,2025_british 2025_japanese,2025_canadian,2025_bahrain; do
  $R/env/bin/python -u -I analysis/stitch_probe.py $R/data $R/bundle/a1_features_unseen_and_sim.npz $R/work/stitch/${tri%%,*} $tri
done
