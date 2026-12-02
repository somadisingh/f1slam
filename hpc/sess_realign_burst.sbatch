#!/bin/bash
#SBATCH --job-name=f1sra
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH --time=00:40:00
#SBATCH --array=0-239%60
#SBATCH --output=/scratch/ss20288/f1/logs/sra_%A_%a.out
# frame_align (SEG 2 / 1 / 4, QSTEP 2, as hpc/align_split_burst.sbatch) for the test clips whose A1 start / end changed
# under the session-adapted A1 (analysis/sess_prep.py prep -> rebuild/$TAG/align/queries/test_changed.csv); OOF and
# holdout rows are reused from rebuild/mlpe/align. Task a: seg = (2,1,4)[a / (20 NCK)], track (a / NCK) % 20, chunk a % NCK.
# Outputs that exist are skipped, so a cancelled array can be resubmitted as is. Then: sess_prep.py merge.
# CPU only (n2c48m24). Any CPU account:
#   env -u SLURM_GET_USER_ENV sbatch -A cs_gy_6643-2026fa --export=ALL,TAG=sess hpc/sess_realign_burst.sbatch
set -euo pipefail
R=/scratch/ss20288/f1
TAG=${TAG:-sess}
NCK=${NCK:-4}
a=$SLURM_ARRAY_TASK_ID
SEGS=(2 1 4)
SEEN_TRACKS=(2025_abu_dhabi 2025_australian 2025_austrian 2025_azerbaijan 2025_bahrain 2025_belgian 2025_british 2025_canadian
             2025_chinese 2025_emilia-romagna 2025_hungarian 2025_italian 2025_japanese 2025_las_vegas 2025_mexico_city 2025_monaco
             2025_qatar 2025_singapore 2025_spanish 2025_united_states)
SEG=${SEGS[$((a / (20 * NCK)))]}
T=${SEEN_TRACKS[$(((a / NCK) % 20))]}
ck=$((a % NCK))
AL=$R/rebuild/$TAG/align
Q=$AL/queries
P=$AL/parts/seg$SEG
if [ "$NCK" = 1 ]; then   # one task per (seg, track): skip if the 4-chunk run already covered it
  [ "$(ls $P/align_${T}_[0-3].csv 2>/dev/null | wc -l)" = 4 ] && { echo "covered by 4 chunks: seg $SEG $T"; exit 0; }
  P=$AL/parts1/seg$SEG
fi
mkdir -p $P
[ -f $P/align_${T}_$ck.csv ] && { echo "exists: seg $SEG $T $ck"; exit 0; }
nt=$SLURM_CPUS_PER_TASK
echo "seg $SEG $T chunk $ck/$NCK ($(date '+%T'))"
cd $R/repo
env -u QPTS -u SHAPE OMP_NUM_THREADS=$nt OPENBLAS_NUM_THREADS=$nt MKL_NUM_THREADS=$nt \
  SEG=$SEG QSTEP=2 OOF_CSV=$Q/empty_oof.csv HO_PARQUET=$Q/empty_ho.parquet TEST_CSV=$Q/test_changed.csv \
  SPEED_OOF=$R/release_assets/speed_folds.npz SPEED_TEST=$R/release_assets/test_speed.npz \
  $R/env/bin/python -u -I src/frame_align.py $R/data $R/work/thumbs_u8 $P.tmp_$a $T $ck $NCK
mv $P.tmp_$a/align_${T}_$ck.csv $P/ && rmdir $P.tmp_$a
echo "done ($(date '+%T'))"
