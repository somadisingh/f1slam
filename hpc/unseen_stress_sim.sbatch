#!/bin/bash
#SBATCH -J f1b_ustress
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -o /scratch/pa2753/f1/logs/f1b_ustress_%j.out
# Codex unseen stress simulation (docs/codex_review.md "Reserve one unseen slot"). $1 = spec file, one run per line:
#   <tag> [VAR=value ...]     (perturbations: NOISE_LAP NOISE_CLIP NOISE_SEED NOISE_BIAS NOISE_SHRINK)
# Each run = drive_refine.py (drive matching + refinement on the two sim triples, SAVE_REFS) with the v4m unseen recipe:
# LOO per-circuit yaw lags, REFINE=1 R_SD=15. Out: work/unseen_stress/runs/<tag> (yaw.npz copied from preds/drive_lagc).
# Runs already finished (sim_refined_rows.pkl present) are skipped. Submit: hpc/race_submit.sh cpu hpc/unseen_stress_sim.sbatch <spec>
R=/scratch/pa2753/f1; W=$R/work/unseen_stress
SPD=${SD:-$R/preds/audio_speed_ho}
LAGS=2025_bahrain=0.29:2025_british=0.19:2025_canadian=0.30:2025_hungarian=0.22:2025_japanese=0.07:2025_singapore=0.28
cd $R/repo_b
while read -r tag rest; do
  [ -z "$tag" ] && continue
  O=$W/runs/$tag
  [ -f $O/sim_refined_rows.pkl ] && { echo "skip $tag"; continue; }
  mkdir -p $O; cp -n $R/preds/drive_lagc/yaw.npz $O/
  echo "=== $tag $rest $(date '+%T')"
  env OMP_NUM_THREADS=16 WORKERS=16 YAW_LAG=0.15 YAW_LAGS=$LAGS VARIANTS=aud12_fit SAVE_REFS=1 SIM_ONLY=1 NO_BASE_CHECK=1 $rest \
    $R/env/bin/python -u -I src/drive_refine.py $R/data $R/bundle $SPD $O 2>&1 | grep -v -i warn
done < "$1"
echo "all done $(date '+%T')"
