#!/bin/bash
# PLAN 14.2 C3 test rows: drive_refine aud12_fit r2 w1.0 on the unseen test pool, ARM=base|c3 (JSCALE=1 JS_SB=0.02).
# Submitted as copies on several accounts / partitions; the first copy to start takes the lock, the rest exit.
#SBATCH --job-name=f1c3t
#SBATCH --time=00:28:00
#SBATCH --output=/scratch/ss20288/f1/logs/c3_test_%x_%j.out
R=/scratch/ss20288/f1
mkdir $R/work/c3/lock_test_$ARM 2>/dev/null || { echo "lock held, exit"; exit 0; }
echo "running $ARM on $SLURM_JOB_PARTITION / $SLURM_JOB_ACCOUNT"
cd $R/repo
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK WORKERS=$SLURM_CPUS_PER_TASK VARIANTS=aud12_fit BEST=aud12_fit,2,1.0 GATE=-1
export NO_BASE_CHECK=1 REF_DIR=$R/work/c3/sim_a0_s0 NOISE_LAP=0.02 NOISE_CLIP=0.03 NOISE_SEED=0
export TEST_REF=$R/share/trackB_bundle_20261201/geo_test_refined.csv
export YAW_LAGS="2025_bahrain=0.29:2025_british=0.19:2025_canadian=0.30:2025_hungarian=0.22:2025_japanese=0.07:2025_singapore=0.28:2025_dutch=0.15:2025_miami=0.21:2025_são_paulo=0.30"
[ "$ARM" = c3 ] && export JSCALE=1 JS_SB=0.02
O=$R/work/c3/test_$ARM
mkdir -p $O; ln -sf $R/work/c3/sim_a0_s0/yaw.npz $O/yaw.npz
../env/bin/python -u -I src/drive_refine.py $R/data $R/share/trackB_bundle_20261201 $R/work/c3/speed $O && touch $O/DONE
