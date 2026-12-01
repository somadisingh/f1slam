#!/bin/bash
#SBATCH --job-name=f1a1loc
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ss20288/f1/logs/a1loc_%j.out
# A1 (CPU is enough: kNN ~5 s/fold on a quarter of the data): PCA -> lap-grouped kNN -> per-track HMM -> OOF eval + test submission.
#   env -u SLURM_GET_USER_ENV sbatch -A <account> --dependency=afterok:<embed jobs> hpc/a1_localise.sbatch
# STAGES (default "pca knn hmm") and HMM_ARGS (e.g. "BETA=30 SIG=2") can be overridden via --export.
set -euo pipefail
R=/scratch/ss20288/f1
E=${EMB:-$R/work/a1_megaloc}
DESC=${DESC:-emb}
cd $R
n=$(ls $E/shard*_part*.npz | wc -l); echo "parts: $n"
# full run: 4 shards x 17 parts of <= 400 clips (25,680 clips); EXPECT=0 skips the check
if [ "${EXPECT:-68}" != 0 ] && [ "$n" -ne "${EXPECT:-68}" ]; then echo "ERROR: expected ${EXPECT:-68} parts"; exit 1; fi
for s in ${STAGES:-pca knn hmm sub}; do
  case $s in
    pca) env/bin/python -u -I src/a1_pca.py $E $R/data 512 ;;
    knn) env/bin/python -u -I src/a1_knn.py $E $R/splits/folds.csv $DESC 64 ;;
    hmm) env/bin/python -u -I src/a1_hmm.py $E $R/data $R/preds/A1_megaloc_$DESC $DESC 22 ${HMM_ARGS:-} ;;
    sub) mkdir -p $R/preds/sub && env/bin/python -u -I src/make_submission.py $R/preds/A1_megaloc_$DESC/test.parquet \
           $R/preds/overlap/test_overlap_labels.csv $R/data/sample_submission.csv $R/preds/sub/sub_a1_overlap.csv 0.8 ;;
  esac
done
