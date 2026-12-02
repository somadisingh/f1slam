#!/bin/bash
#SBATCH --job-name=f1sess
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH --time=00:40:00
#SBATCH --array=0-2
#SBATCH --output=/scratch/ss20288/f1/logs/sess_%A_%a.out
# Session adaptation of the fused A1 (src/a1_session.py): pseudo-labelled frames of other clips in the same pool join
# the kNN lists -> a1_hmm REFINE=2 -> chain decoding (CHAIN_PATH=pp), as hpc/a1_mlpe.sbatch. One variant per array task.
# OOF pool = no-harm simulation (pseudo positions from v5m's OOF path_audio rows); test pool = v5m rows.
# CPU only (n2c48m24, 24 cpu / 20G; a1_hmm 3.5 min, chain 2.5 min). Stages whose output exists are skipped, so a job
# cancelled by burst can simply be resubmitted. Any CPU account:
#   env -u SLURM_GET_USER_ENV sbatch -A cs_gy_6643-2026fa hpc/a1_session_burst.sbatch
set -euo pipefail
R=/scratch/ss20288/f1
V=(a85 a00 a85d2)                     # variant names
AFF=(0.85 0.0 0.85)
DEL=(0.0 0.0 0.02)
i=$SLURM_ARRAY_TASK_ID
N=sess_${V[$i]}
E=$R/work/a1_$N
NW=$(( SLURM_CPUS_PER_TASK - 2 ))
cd $R/repo
echo "=== $N: AFF_MIN ${AFF[$i]} DELTA ${DEL[$i]} ($(date '+%T'))"
[ -f $E/a1_knn_emb.npz ] || AFF_MIN=${AFF[$i]} DELTA=${DEL[$i]} K2=16 PMIN=0.99 THREADS=$SLURM_CPUS_PER_TASK \
  FORCE_CSVS=$R/release_assets/exact_footage_638.csv:$R/rebuild/mlpe_v5m/anchors/rows_v5l.csv \
  $R/env/bin/python -u -I src/a1_session.py $R/work/a1_mlpe $R/data $R/preds/A1_mlpe_chain_pp \
    $R/rebuild/mlpe/align/align_seg2full $R/rebuild/mlpe_v5m/oof_rows_v4e.csv $R/rebuild/mlpe_v5m/ho_rows_v4e.csv \
    $R/rebuild/mlpe_v5m/sub_v5m.csv $R/work/overlap/pairs_same.csv $E
echo "=== hmm ($(date '+%T'))"
[ -f $R/preds/A1_${N}_r2/test.parquet ] || $R/env/bin/python -u -I src/a1_hmm.py $E $R/data $R/preds/A1_${N}_r2 emb $NW REFINE=2
echo "=== chain ($(date '+%T'))"
[ -f $R/preds/A1_${N}_chain_pp/test.parquet ] || CHAIN_PATH=pp $R/env/bin/python -u -I src/chain_a1.py $E $R/data \
  $R/preds/A1_${N}_r2 $R/work/overlap/pairs_same.csv $R/preds/A1_${N}_chain_pp emb $NW REFINE=2
echo "all stages done ($(date '+%T'))"
