#!/bin/bash
#SBATCH --job-name=f1mlpe
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/ss20288/f1/logs/a1_mlpe_%j.out
# A1 on the fused MegaLoc + PE-core descriptor (src/fuse_pe.py): fuse -> kNN (GPU) -> HMM REFINE=2 -> chain decoding
# (CHAIN_PATH=pp); uses one GPU (the 2-GPU partition only takes gpu:2). Submitted once per account and on both A100 partitions; the first copy to start takes the lock
# and cancels the others (a requeued holder keeps it). Stages whose output exists are skipped.
#   for a in cs_gy_6643-2026fa cs_gy_6923-2026fa cs_gy_9223_int3-2026fa; do
#     env -u SLURM_GET_USER_ENV sbatch -A $a hpc/a1_mlpe.sbatch
#     env -u SLURM_GET_USER_ENV sbatch -A $a -p c12m85-a100-1 --gres=gpu:1 --cpus-per-task=12 --mem=80G hpc/a1_mlpe.sbatch; done
set -euo pipefail
R=/scratch/ss20288/f1
E=$R/work/a1_mlpe
mkdir -p $E
if mkdir $E/.run_lock 2>/dev/null; then echo $SLURM_JOB_ID > $E/.run_lock/job
elif [ "$(cat $E/.run_lock/job 2>/dev/null)" != "$SLURM_JOB_ID" ]; then echo "another copy holds the lock"; exit 0; fi
for j in $(squeue -u $USER -h -n f1mlpe -o %i); do [ "$j" != "$SLURM_JOB_ID" ] && scancel $j || true; done
cd $R
NW=$(( SLURM_CPUS_PER_TASK - 2 ))
[ -f $E/a1_frames.npz ] || env/bin/python -u -I src/fuse_pe.py $R/work/a1_megaloc $R/work/pe_core $E
[ -f $E/a1_knn_emb.npz ] || env/bin/python -u -I src/a1_knn.py $E $R/splits/folds.csv emb 64
[ -f $R/preds/A1_mlpe_r2/test.parquet ] || env/bin/python -u -I src/a1_hmm.py $E $R/data $R/preds/A1_mlpe_r2 emb $NW REFINE=2
[ -f $R/preds/A1_mlpe_chain_pp/test.parquet ] || CHAIN_PATH=pp env/bin/python -u -I src/chain_a1.py $E $R/data \
  $R/preds/A1_mlpe_r2 $R/work/overlap/pairs_same.csv $R/preds/A1_mlpe_chain_pp emb $NW REFINE=2
echo "all stages done"
